/* vl_probe.c —— 验证 .rkllm 能不能接多模态输入（假特征，不接摄像头）
 *
 * 目的只有一个：确认 RKLLM_INPUT_MULTIMODAL 这条通路能不能走通，
 * 以及 n_image_tokens / embed 长度这两个数填多少才被接受。
 * 特征是假的（全 0），所以回答必然没意义 —— 只看「报不报错」。
 *
 * 编译：
 *   g++ -O2 vl_probe.c -I. ./lib/librkllmrt.so -o vl_probe
 * 运行：
 *   LD_LIBRARY_PATH=./lib ./vl_probe qwen3-vl-2b-instruct_w8a8_rk3588.rkllm [NIMG] [NTOK] [ELEN] [W] [H]
 *   默认 1 196 2048 448 448（196 = 14*14，来自 vision.rknn 的输出）
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <vector>

#include "rkllm.h"

static LLMHandle g_llm = nullptr;
static int g_chars = 0;
static int g_error = 0;

static int callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    (void)userdata;
    if (state == RKLLM_RUN_FINISH) {
        printf("\n[FINISH]\n");
    } else if (state == RKLLM_RUN_ERROR) {
        g_error = 1;
        printf("\n[RUN_ERROR]\n");
    } else if (state == RKLLM_RUN_NORMAL) {
        if (result->text) {
            printf("%s", result->text);
            fflush(stdout);
            g_chars += (int)strlen(result->text);
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *model = argc > 1 ? argv[1]
        : "qwen3-vl-2b-instruct_w8a8_rk3588.rkllm";
    size_t n_image  = argc > 2 ? (size_t)atoi(argv[2]) : 1;
    size_t n_tokens = argc > 3 ? (size_t)atoi(argv[3]) : 196;
    size_t e_len    = argc > 4 ? (size_t)atoi(argv[4]) : 2048;
    size_t width    = argc > 5 ? (size_t)atoi(argv[5]) : 448;
    size_t height   = argc > 6 ? (size_t)atoi(argv[6]) : 448;
    /* 第 7 个参数：真实的 image_embed 文件（float32 裸数组）。
       不传就用假特征，只验证通路；传了就看到真正基于图的回答。 */
    const char *embed_path = argc > 7 ? argv[7] : nullptr;

    /* 第 8 个参数之后是可选开关：
         --img-start S / --img-content S / --img-end S   图片在 prompt 里的标记
         --prompt S                                     自定义 prompt
       不填就保留 rkllm_createDefaultParam() 的默认值。 */
    const char *img_start = nullptr, *img_end = nullptr, *img_content = nullptr;
    const char *prompt = "<image>\n请描述这张图片的内容。";
    for (int i = 8; i < argc; ++i) {
        if (!strcmp(argv[i], "--img-start") && i + 1 < argc) img_start = argv[++i];
        else if (!strcmp(argv[i], "--img-end") && i + 1 < argc) img_end = argv[++i];
        else if (!strcmp(argv[i], "--img-content") && i + 1 < argc) img_content = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else {
            printf("不认识的参数: %s\n", argv[i]);
            return 1;
        }
    }

    printf("=== vl_probe ===\n");
    printf("模型: %s\n", model);
    printf("n_image=%zu  n_image_tokens=%zu  embed_len=%zu  %zux%zu\n",
           n_image, n_tokens, e_len, width, height);
    printf("特征: %s\n", embed_path ? embed_path : "（假特征，全 0 附近）");
    printf("prompt: %s\n", prompt);

    RKLLMParam param = rkllm_createDefaultParam();
    printf("\n--- 默认的图片标记（rkllm_createDefaultParam）---\n");
    printf("img_start   = %s\n", param.img_start ? param.img_start : "(null)");
    printf("img_content = %s\n", param.img_content ? param.img_content : "(null)");
    printf("img_end     = %s\n", param.img_end ? param.img_end : "(null)");
    printf("\n");

    param.model_path = model;
    param.max_new_tokens = 128;
    param.max_context_len = 4096;
    param.top_k = 1;
    param.top_p = 0.95;
    param.temperature = 0.8;
    param.repeat_penalty = 1.1;
    param.skip_special_token = true;
    param.extend_param.embed_flash = 1;
    if (img_start) param.img_start = img_start;
    if (img_end) param.img_end = img_end;
    if (img_content) param.img_content = img_content;
    if (img_start || img_end || img_content)
        printf("覆盖后: start=%s content=%s end=%s\n",
               param.img_start, param.img_content, param.img_end);

    int ret = rkllm_init(&g_llm, &param, callback);
    if (ret != 0) {
        printf("rkllm_init 失败 ret=%d\n", ret);
        return 1;
    }
    printf("rkllm_init 成功\n\n");

    /* 特征缓冲区：按需要的量分配，再留 4 倍余量。
       运行时内部按它自己的元数据计算读取长度，宁可多给，避免越界读。 */
    size_t need = n_image * n_tokens * e_len;
    size_t alloc = need * 4 + 1024;
    std::vector<float> embed(alloc, 0.0f);
    if (embed_path) {
        FILE *fp = fopen(embed_path, "rb");
        if (!fp) {
            printf("打不开特征文件: %s\n", embed_path);
            rkllm_destroy(g_llm);
            return 1;
        }
        size_t got = fread(embed.data(), sizeof(float), need, fp);
        fclose(fp);
        printf("读入 %zu / %zu 个 float32\n", got, need);
        if (got < need) {
            printf("特征文件太小，退出\n");
            rkllm_destroy(g_llm);
            return 1;
        }
    } else {
        /* 全 0 会让模型完全忽略图像，正好 —— 我们只想看通路通不通。
           但全 0 也可能触发某些 NaN 分支，混一点点确定性的小扰动。 */
        for (size_t i = 0; i < need; ++i)
            embed[i] = 0.001f * (float)((int)(i % 11) - 5);
    }

    RKLLMInput input;
    memset(&input, 0, sizeof(input));
    input.role = "user";
    input.enable_thinking = false;
    input.input_type = RKLLM_INPUT_MULTIMODAL;
    input.multimodal_input.prompt = (char *)prompt;
    input.multimodal_input.image_embed = embed.data();
    input.multimodal_input.n_image = n_image;
    input.multimodal_input.n_image_tokens = n_tokens;
    input.multimodal_input.image_width = width;
    input.multimodal_input.image_height = height;

    RKLLMInferParam infer;
    memset(&infer, 0, sizeof(infer));
    infer.mode = RKLLM_INFER_GENERATE;
    infer.keep_history = 0;

    printf("--- 发送多模态输入 ---\n");
    ret = rkllm_run(g_llm, &input, &infer, nullptr);

    printf("\n--- 结果 ---\n");
    printf("rkllm_run ret=%d  输出字符数=%d  运行错误=%d\n",
           ret, g_chars, g_error);
    if (ret == 0 && g_error == 0)
        printf("结论: 这个组合被接受了（通路成立）\n");
    else
        printf("结论: 被拒绝，看上面 rkllm 的 E 级日志\n");

    rkllm_destroy(g_llm);
    g_llm = nullptr;
    return (ret == 0 && g_error == 0) ? 0 : 2;
}
