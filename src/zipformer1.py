"""Zipformer streaming ASR on RK3588 (RKNNLite), with an ONNX CPU backend.

    python zipformer1.py --encoder_model_path ../model/encoder.rknn \
        --decoder_model_path ../model/decoder.rknn \
        --joiner_model_path ../model/joiner.rknn \
        --audio_path ../model/check.wav

来源：
    改编自 Rockchip 官方的 Zipformer ASR demo（rknn_model_zoo 里的
    zipformer 示例）。上游代码以 Apache-2.0 发布。

本项目改动：
    1. 修复了编码器 cache 偶尔出现 704.0 / 11264.0 这种不可能值的 bug
       （见下面的 CACHE_LIMIT 和 BaseModel.repair_caches）——
       不修的话，一个坏 cache 会让之后几秒的语音全识别错。
    2. 加了 init_encoder_input()，每段音频前清零跨 chunk 的缓存状态。
       漏了这一步的后果是「第二次识别开始乱码」，很难查。
    3. 封装成可以被 asr_llm_tts.load_asr() 调用的模块。

调用方式：不要直接跑这个文件，用 src/asr_llm_tts.py 里的 load_asr()。
"""
from pathlib import Path
import argparse
import warnings

import kaldifeat
import numpy as np
import scipy.signal
import soundfile as sf
import torch

# --- Encoder cache guard -----------------------------------------------------
# The RKNN encoder occasionally returns 704.0 / 11264.0 in one channel of
# cached_val2_2 (all frames of one batch element) while the encoder features of
# that chunk are still accurate. Feeding such a value back into the next chunk
# destroys seconds of speech, so a cache that cannot be real is repaired
# immediately (see BaseModel.repair_caches).
#
# The value repeats exactly across calls with identical inputs, so retrying the
# encoder never changed it: repair is the only recovery path.
CACHE_LIMIT = 100.0          # real caches stay below 10; the fault writes 704
CACHE_COPY_TOLERANCE = 0.02  # a copied cache window comes back FP16-rounded
CACHE_COPY_RELATIVE = 1e-3
CACHE_COPY_MAJORITY = 0.75   # one bad channel of 96 still matches the rest


class BaseModel():
    # Set False in a diagnostic subclass that needs the runtime's raw caches.
    cache_guard = True

    def __init__(self, chunk_size=32):
        if chunk_size not in (32, 96):
            raise ValueError('chunk_size must be 32 or 96 and match the exported models')
        self.segment = chunk_size + 7
        self.offset = chunk_size
        lengths = [2 * chunk_size, chunk_size, chunk_size // 2,
                   chunk_size // 4, chunk_size]
        # The export's positional input order: x, then each cache group.
        self.model_config = {'x': [1, self.segment, 80]}
        for group in ('len', 'avg', 'key', 'val', 'val2', 'conv1', 'conv2'):
            for i, length in enumerate(lengths):
                if group == 'len':
                    shape = [2, 1]
                elif group == 'avg':
                    shape = [2, 1, 256]
                elif group in ('conv1', 'conv2'):
                    shape = [2, 1, 256, 30]
                else:
                    shape = [2, length, 1, 192 if group == 'key' else 96]
                self.model_config[f'cached_{group}_{i}'] = shape
        self.encoder = self.decoder = self.joiner = None

    def load_models(self, encoder_path, decoder_path, joiner_path):
        try:
            self.encoder = self.init_model(encoder_path)
            self.decoder = self.init_model(decoder_path)
            self.joiner = self.init_model(joiner_path)
        except Exception:
            self.release_model()
            raise

    def init_encoder_input(self):
        self.encoder_input = []
        self.encoder_input_dict = {}
        for input_name, shape in self.model_config.items():
            dtype = np.int64 if 'cached_len' in input_name else np.float32
            data = np.zeros(shape, dtype=dtype)
            self.encoder_input.append(data)
            self.encoder_input_dict[input_name] = data

    def set_encoder_frames(self, x):
        data = np.ascontiguousarray(x.numpy(), dtype=np.float32)
        expected = tuple(self.model_config['x'])
        if data.shape != expected:
            raise ValueError(f'Encoder x shape {data.shape}; expected {expected}')
        self.encoder_input[0] = data
        self.encoder_input_dict['x'] = data

    def update_encoder_input(self, out, model_type):
        if not isinstance(out, (list, tuple)) or len(out) != len(self.model_config):
            raise RuntimeError(f'{model_type} encoder must return {len(self.model_config)} outputs (features and caches)')
        if not isinstance(out[0], np.ndarray) or out[0].ndim != 3 or out[0].shape[0] != 1:
            raise RuntimeError(f'{model_type} encoder features must have shape [1, T, C]')
        for idx, input_name in enumerate(self.encoder_input_dict):
            if idx == 0:
                continue
            data = out[idx]
            expected = tuple(self.model_config[input_name])
            transpose = idx > 10 and model_type == 'rknn'
            raw_expected = (expected[0], expected[3], expected[1], expected[2]) if transpose else expected
            # Accept the model's cache layout or the known RKNN NCHW output layout.
            if isinstance(data, np.ndarray) and data.shape == expected:
                pass
            elif transpose and isinstance(data, np.ndarray) and data.shape == raw_expected:
                data = self.convert_nchw_to_nhwc(data)
            else:
                raise RuntimeError(
                    f'{model_type} encoder {input_name} output shape '
                    f'{getattr(data, "shape", None)}; expected {expected}'
                    f' or {raw_expected} (chunk_size={self.offset}). '
                    'Check the model profile and output layout.')
            # The length caches are int64 frame counts in the model, but RKNN
            # returns them as float32; cast back so the input dtype always matches.
            if 'cached_len' in input_name:
                data = np.asarray(data, dtype=np.int64)
            # Always copy: the runtime may reuse its output buffers on the next
            # call, and these caches must stay valid until the next chunk.
            data = np.array(data, copy=True, order='C')
            self.encoder_input[idx] = data
            self.encoder_input_dict[input_name] = data

    def convert_nchw_to_nhwc(self, src):
        return np.transpose(src, (0, 2, 3, 1))

    def cache_window_axis(self, array):
        """Axis along which a sliding cache window advances, or None if static."""
        if array.ndim != 4:
            return None
        if array.shape[1] > 1:
            return 1
        if array.shape[3] > 1:
            return 3
        return None

    def cache_problem(self, returned, is_length=False):
        """Name a corrupt cache result, or None when it looks trustworthy."""
        if not np.isfinite(returned).all():
            return 'non-finite values'
        if is_length:
            # Frame counts grow with the audio, so there is no fixed ceiling.
            return None
        worst = float(np.max(np.abs(returned.astype(np.float64)))) if returned.size else 0.0
        if worst > CACHE_LIMIT:
            return f'implausible magnitude {worst:.6g}'
        return None

    def repair_cache(self, sent, returned):
        """Undo a cache copy the runtime performed incorrectly.

        The encoder slides its caches by copying the sent tail forward, so the
        returned cache must still contain that tail unchanged (within FP16
        rounding). Those frames are verifiable; only the freshly computed part
        is unknown. Restoring the copy drops the corrupt values and keeps the
        new ones.
        """
        sent = np.asarray(sent)
        returned = np.asarray(returned)
        axis = self.cache_window_axis(sent)
        if axis is None or sent.shape != returned.shape:
            return returned, None
        length = sent.shape[axis]
        best = {'shift': None, 'fraction': 0.0, 'tolerance': 0.0}
        for shift in range(1, length):
            kept = np.take(returned, range(0, length - shift), axis=axis)
            original = np.take(sent, range(shift, length), axis=axis)
            # An all-zero window matches every shift, so it proves nothing:
            # that is the first chunk, where the caches start out empty.
            if not np.any(original):
                continue
            delta = np.abs(kept.astype(np.float64) - original.astype(np.float64))
            tolerance = CACHE_COPY_TOLERANCE + CACHE_COPY_RELATIVE * float(
                np.max(np.abs(original.astype(np.float64))))
            fraction = float(np.mean(delta <= tolerance))
            if fraction > best['fraction']:
                best = {'shift': shift, 'fraction': fraction,
                        'tolerance': tolerance, 'delta': delta}
        if best['shift'] is None or best['fraction'] < CACHE_COPY_MAJORITY:
            return returned, None
        shift = best['shift']
        fixed = np.array(returned, copy=True, order='C')
        index = [slice(None)] * fixed.ndim
        index[axis] = slice(0, length - shift)
        fixed[tuple(index)] = np.take(sent, range(shift, length), axis=axis)
        repaired = int(np.count_nonzero(best['delta'] > best['tolerance']))
        return fixed, {'shift': shift, 'repaired': repaired,
                       'matched_fraction': round(best['fraction'], 4)}

    def repair_caches(self, out, sent):
        """Make every cache returned for this chunk usable.

        The copied frames are restored from `sent`; an implausible entry that
        remains (the new frames of the bad channel) falls back to its one-chunk
        old value, which is far closer to the truth than 704.0.
        """
        repaired = []
        for idx, input_name in enumerate(self.encoder_input_dict):
            if idx == 0:
                continue
            value = np.asarray(out[idx])
            is_length = 'cached_len' in input_name
            if (value.shape != tuple(self.model_config[input_name])
                    or self.cache_problem(value, is_length) is None):
                continue
            fixed, detail = self.repair_cache(sent[idx - 1], value)
            value = fixed if detail is not None else np.array(value, copy=True, order='C')
            bad = ~np.isfinite(value)
            if not is_length:
                bad |= np.abs(value.astype(np.float64)) > CACHE_LIMIT
            if bad.any():
                value[bad] = np.asarray(sent[idx - 1])[bad]
            out[idx] = value
            note = '' if detail is None else (
                f' shift={detail["shift"]}, copied={detail["repaired"]}')
            repaired.append(f'{input_name}{note}, patched={int(bad.sum())}')
        if repaired:
            print(f'[cache-guard] repaired {"; ".join(repaired)}', flush=True)

    def init_model(self, model_path):
        raise NotImplementedError

    def release_model(self):
        raise NotImplementedError

    def run_encoder(self, x):
        raise NotImplementedError

    def run_decoder(self, decoder_input):
        raise NotImplementedError

    def run_joiner(self, encoder_out, decoder_out):
        raise NotImplementedError

    def run_greedy_search(self, frames, context_size, decoder_out, hyp,
                          num_processed_frames, timestamp, frame_offset):
        encoder_out = self.run_encoder(frames).squeeze(0)
        blank_id = 0
        unk_id = 2
        if decoder_out is None and hyp is None:
            hyp = [blank_id] * context_size
            decoder_input = np.array([hyp], dtype=np.int64)
            decoder_out = self.run_decoder(decoder_input)
        T = encoder_out.shape[0]
        for t in range(T):
            cur_encoder_out = encoder_out[t: t + 1]
            joiner_out = self.run_joiner(cur_encoder_out, decoder_out).squeeze(0)
            y = int(np.argmax(joiner_out, axis=0))
            if y != blank_id and y != unk_id:
                timestamp.append(frame_offset + t)
                hyp.append(y)
                decoder_input = np.array([hyp[-context_size:]], dtype=np.int64)
                decoder_out = self.run_decoder(decoder_input)
        frame_offset += T
        return hyp, decoder_out, timestamp, frame_offset


class OnnxModel(BaseModel):
    """CPU reference backend, used by the comparison probes."""

    def __init__(self, encoder_model_path, decoder_model_path, joiner_model_path,
                 chunk_size=32):
        super().__init__(chunk_size)
        self.load_models(encoder_model_path, decoder_model_path, joiner_model_path)
        try:
            inputs = self.encoder.get_inputs()
            if [item.name for item in inputs] != list(self.model_config):
                raise ValueError('ONNX encoder input order does not match this Zipformer export')
            for item in inputs:
                expected = self.model_config[item.name]
                if len(item.shape) != len(expected) or any(
                        isinstance(actual, int) and actual != size
                        for actual, size in zip(item.shape, expected)):
                    raise ValueError(
                        f'ONNX {item.name} shape {item.shape}; expected {expected}. '
                        f'Check --chunk_size (currently {self.offset}).')
        except Exception:
            self.release_model()
            raise

    def init_model(self, model_path):
        import onnxruntime

        return onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])

    def release_model(self):
        self.encoder = self.decoder = self.joiner = None

    def run_encoder(self, x):
        self.set_encoder_frames(x)
        out = self.encoder.run(None, self.encoder_input_dict)
        self.update_encoder_input(out, 'onnx')
        return out[0]

    def run_decoder(self, decoder_input):
        return self.decoder.run(None, {self.decoder.get_inputs()[0].name: decoder_input})[0]

    def run_joiner(self, encoder_out, decoder_out):
        return self.joiner.run(None, {
            self.joiner.get_inputs()[0].name: encoder_out,
            self.joiner.get_inputs()[1].name: decoder_out})[0]


class RKNNModel(BaseModel):
    def __init__(self, encoder_model_path, decoder_model_path, joiner_model_path,
                 chunk_size=32):
        super().__init__(chunk_size)
        self.load_models(encoder_model_path, decoder_model_path, joiner_model_path)

    def init_model(self, model_path):
        from rknnlite.api import RKNNLite

        rknn = RKNNLite(verbose=False)
        try:
            ret = rknn.load_rknn(model_path)
            if ret != 0:
                raise RuntimeError(f'Load RKNN model {model_path!r} failed (code {ret})')
            ret = rknn.init_runtime()
            if ret != 0:
                raise RuntimeError(f'Init RKNN runtime for {model_path!r} failed (code {ret})')
        except Exception:
            try:
                rknn.release()
            except Exception as exc:
                warnings.warn(f'RKNN cleanup failed: {exc}')
            raise
        return rknn

    def release_model(self):
        for name in ('encoder', 'decoder', 'joiner'):
            model = getattr(self, name, None)
            setattr(self, name, None)
            if model is not None:
                try:
                    model.release()
                except Exception as exc:
                    warnings.warn(f'Could not release RKNN {name}: {exc}')

    def inference(self, name, inputs, data_format=None):
        kwargs = {'inputs': inputs}
        if data_format is not None:
            if len(data_format) != len(inputs):
                raise ValueError('data_format must have one entry per input')
            kwargs['data_format'] = data_format
        try:
            out = getattr(self, name).inference(**kwargs)
        except Exception as exc:
            raise RuntimeError(f'RKNN {name} inference failed: {exc}') from exc
        if not isinstance(out, (list, tuple)) or not out or any(
                not isinstance(value, np.ndarray) or value.size == 0 for value in out):
            raise RuntimeError(f'RKNN {name} inference returned missing or invalid outputs')
        return out

    def run_encoder(self, x):
        self.set_encoder_frames(x)
        # Measured at chunk 1 (non-zero caches) against the ONNX encoder: this
        # graph reads its 4-D caches as NHWC. Sending the ONNX-layout buffers
        # unchanged gives feature error ~0.60; reordering the bytes to NHWC and
        # declaring 'nhwc' gives ~0.012. Between chunks the caches stay in ONNX
        # layout, as returned by this runtime and verified against ONNX.
        #
        # Snapshot the caches: the runtime may overwrite the buffers it is
        # handed, and the repair needs the sent values.
        sent = [np.array(value, copy=True, order='C') for value in self.encoder_input[1:]]
        out = self.normalize_caches(
            self.inference('encoder',
                           self.encoder_payload(self.encoder_input[0], sent),
                           data_format=self.encoder_formats()))
        if self.cache_guard:
            self.repair_caches(out, sent)
        self.update_encoder_input(out, 'rknn')
        return out[0]

    def normalize_caches(self, out):
        """Put RKNN 4-D cache outputs back into the model's ONNX layout."""
        values = list(out)
        for idx, input_name in enumerate(self.encoder_input_dict):
            if idx <= 10:
                # x, length and average caches are not transposed.
                continue
            value = values[idx]
            expected = tuple(self.model_config[input_name])
            raw = (expected[0], expected[3], expected[1], expected[2])
            if (isinstance(value, np.ndarray) and value.shape == raw
                    and raw != expected):
                values[idx] = self.convert_nchw_to_nhwc(value)
        return values

    def encoder_payload(self, frames, caches):
        """Build the RKNN input list from frames plus a cache snapshot (ONNX layout).

        Every buffer is a fresh copy: the snapshots must survive the call for
        the repair that follows it.
        """
        names = [name for name in self.model_config if name != 'x']
        inputs = [np.array(frames, copy=True, order='C')]
        for name, value in zip(names, caches):
            shape = tuple(self.model_config[name])
            if len(shape) == 4:
                value = np.ascontiguousarray(np.transpose(value, (0, 2, 3, 1)))
            inputs.append(np.array(value, copy=True, order='C').reshape(shape))
        return inputs

    def encoder_formats(self):
        names = [name for name in self.model_config if name != 'x']
        return ['nchw'] + ['nhwc' if len(self.model_config[name]) == 4 else 'nchw'
                           for name in names]

    def run_decoder(self, decoder_input):
        return self.inference('decoder', [np.ascontiguousarray(decoder_input)])[0]

    def run_joiner(self, encoder_out, decoder_out):
        return self.inference('joiner', [np.ascontiguousarray(encoder_out),
                                         np.ascontiguousarray(decoder_out)])[0]


def read_vocab(tokens_file):
    vocab = {}
    with open(tokens_file, 'r', encoding='utf-8') as f:
        for line in f:
            fields = line.strip().rsplit(maxsplit=1)
            if not fields:
                continue
            if len(fields) == 1:
                value, key = '', fields[0]
            else:
                value, key = fields
            vocab[str(int(key))] = value
    return vocab


def build_model(args):
    paths = [args.encoder_model_path, args.decoder_model_path, args.joiner_model_path]
    extensions = {Path(path).suffix.lower() for path in paths}
    if extensions == {'.rknn'}:
        model_class = RKNNModel
    elif extensions == {'.onnx'}:
        model_class = OnnxModel
    else:
        raise ValueError('Encoder, decoder and joiner must all be .rknn or all be .onnx; '
                         'mixed formats are not supported')
    return model_class(*paths, chunk_size=args.chunk_size)


def run_model(model, audio_data, sample_rate=16000):
    if audio_data.numel() == 0:
        raise ValueError('Audio is empty')
    if audio_data.ndim != 1 or sample_rate != 16000:
        raise ValueError('run_model requires mono audio resampled to 16000 Hz')
    opts = kaldifeat.FbankOptions()
    opts.frame_opts.samp_freq = sample_rate
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    fbank = kaldifeat.OnlineFbank(opts)

    num_processed_frames = 0
    segment = model.segment
    offset = model.offset
    context_size = 2
    hyp = None
    decoder_out = None
    fbank.accept_waveform(sampling_rate=sample_rate, waveform=audio_data)
    num_frames = fbank.num_frames_ready
    if num_frames == 0:
        raise ValueError('Audio is too short to produce feature frames')
    timestamp = []
    frame_offset = 0

    # Keep the original frame count as the stopping point, excluding padding.
    while num_processed_frames < num_frames:
        missing_frames = num_processed_frames + segment - fbank.num_frames_ready
        if missing_frames > 0:
            tail_padding = torch.zeros(missing_frames * (sample_rate // 100),
                                       dtype=torch.float32)
            fbank.accept_waveform(sampling_rate=sample_rate, waveform=tail_padding)
        if fbank.num_frames_ready < num_processed_frames + segment:
            raise RuntimeError('Not enough feature frames after tail padding')
        frames = [fbank.get_frame(num_processed_frames + i) for i in range(segment)]
        frames = torch.cat(frames, dim=0).unsqueeze(0)
        hyp, decoder_out, timestamp, frame_offset = model.run_greedy_search(
            frames, context_size, decoder_out, hyp, num_processed_frames,
            timestamp, frame_offset)
        num_processed_frames += offset

    return hyp[context_size:], timestamp


def post_process(hyp, vocab, timestamp):
    text = ''.join(vocab[str(i)] for i in hyp).replace('▁', ' ').strip()
    frame_shift_s = 10 / 1000.0 * 4
    return text, [round(frame_shift_s * t, 2) for t in timestamp]


def ensure_sample_rate(waveform, original_sample_rate, desired_sample_rate=16000):
    if original_sample_rate != desired_sample_rate:
        desired_length = int(round(float(len(waveform)) / original_sample_rate
                                   * desired_sample_rate))
        if desired_length == 0:
            raise ValueError('Audio is too short to resample')
        waveform = scipy.signal.resample(waveform, desired_length)
    return waveform, desired_sample_rate


def ensure_channels(waveform):
    if waveform.ndim not in (1, 2):
        raise ValueError(f'Unexpected audio shape {waveform.shape}')
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1)
    return waveform


def main():
    parser = argparse.ArgumentParser(
        description='Zipformer streaming ASR on RK3588 (RKNNLite) or ONNX Runtime')
    parser.add_argument('--encoder_model_path', type=str, required=True,
                        help='encoder .rknn or .onnx path')
    parser.add_argument('--decoder_model_path', type=str, required=True,
                        help='decoder .rknn or .onnx path')
    parser.add_argument('--joiner_model_path', type=str, required=True,
                        help='joiner .rknn or .onnx path')
    parser.add_argument('--chunk_size', type=int, choices=(32, 96), default=32,
                        help='must match the exported encoder: 32 for 39-frame input, '
                             '96 for 103-frame input')
    model_dir = Path(__file__).resolve().parent.parent / 'model'
    parser.add_argument('--audio_path', type=str, default=str(model_dir / 'test.wav'),
                        help='input audio path')
    parser.add_argument('--tokens_path', type=str, default=str(model_dir / 'tokens.txt'),
                        help='matching tokens.txt path')
    parser.add_argument('--timestamps', action='store_true',
                        help='also print the time of each token')
    # Accepted so older command lines keep working; nothing reads it.
    parser.add_argument('--target', type=str, default='rk3588', help=argparse.SUPPRESS)
    args = parser.parse_args()

    model = None
    try:
        for label, path in (('Encoder model', args.encoder_model_path),
                            ('Decoder model', args.decoder_model_path),
                            ('Joiner model', args.joiner_model_path),
                            ('Tokens', args.tokens_path), ('Audio', args.audio_path)):
            if not Path(path).is_file():
                raise FileNotFoundError(f'{label} file not found: {path}')
        vocab = read_vocab(args.tokens_path)
        if not vocab:
            raise ValueError('Tokens file is empty')
        audio_data, sample_rate = sf.read(args.audio_path, dtype='float32')
        if audio_data.size == 0:
            raise ValueError('Audio is empty')
        audio_data = ensure_channels(audio_data)
        audio_data, sample_rate = ensure_sample_rate(audio_data, sample_rate)
        audio_data = torch.tensor(audio_data, dtype=torch.float32)

        model = build_model(args)
        model.init_encoder_input()
        hyp, timestamp = run_model(model, audio_data, sample_rate)
        text, timestamp = post_process(hyp, vocab, timestamp)
        print(text)
        if args.timestamps:
            print('Timestamps (s):', timestamp)
    except Exception as exc:
        parser.exit(1, f'Zipformer failed: {exc}\n')
    finally:
        if model is not None:
            model.release_model()


if __name__ == '__main__':
    main()
