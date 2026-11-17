// Copyright (c) 2025 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string.h>
#include <unistd.h>
#include <string>
#include "rkllm.h"
#include <fstream>
#include <iostream>
#include <csignal>
#include <vector>
#include <sys/resource.h>


using namespace std;
LLMHandle llmHandle = nullptr;

// --- 管道模式 ---------------------------------------------------------------
// 不加参数时仍是原来的交互式 REPL。加 --pipe 后程序变成一问一答的过滤器，
// 方便 Python 用 subprocess 驱动：
//
//   程序 -> 调用方   <<<READY>>>          模型加载完成，可以开始提问
//   调用方 -> 程序    一行 prompt
//   程序 -> 调用方   回答正文（可能多行）
//   程序 -> 调用方   <<<END>>> 或 <<<FAILED>>>   回答结束
//
// 回答正文和运行时日志共用 stdout，调用方需要过滤 "^[IWED] rkllm:" 开头的行。
static bool g_pipe = false;   // 管道模式
static bool g_think = false;  // 是否输出思考块，默认关，否则 TTS 会把思考念出来
static int  g_status = 0;     // 0=未结束 1=正常结束 2=出错

void exit_handler(int signal)
{
    if (llmHandle != nullptr)
    {
        {
            cout << "程序即将退出" << endl;
            LLMHandle _tmp = llmHandle;
            llmHandle = nullptr;
            rkllm_destroy(_tmp);
        }
    }
    exit(signal);
}

int callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    if (state == RKLLM_RUN_FINISH)
    {
        g_status = 1;
        // 管道模式的结束标记由主循环统一打印，这里不打换行，免得混进正文。
        if (!g_pipe) {
            printf("\n");
        }
    } else if (state == RKLLM_RUN_ERROR) {
        g_status = 2;
        if (!g_pipe) {
            printf("\\run error\n");
        }
    } else if (state == RKLLM_RUN_NORMAL) {
        /* ================================================================================================================
        若使用GET_LAST_HIDDEN_LAYER功能,callback接口会回传内存指针:last_hidden_layer,token数量:num_tokens与隐藏层大小:embd_size
        通过这三个参数可以取得last_hidden_layer中的数据
        注:需要在当前callback中获取,若未及时获取,下一次callback会将该指针释放
        ===============================================================================================================*/
        if (!g_pipe && result->last_hidden_layer.embd_size != 0 && result->last_hidden_layer.num_tokens != 0) {
            int data_size = result->last_hidden_layer.embd_size * result->last_hidden_layer.num_tokens * sizeof(float);
            printf("\ndata_size:%d",data_size);
            std::ofstream outFile("last_hidden_layer.bin", std::ios::binary);
            if (outFile.is_open()) {
                outFile.write(reinterpret_cast<const char*>(result->last_hidden_layer.hidden_states), data_size);
                outFile.close();
                std::cout << "Data saved to output.bin successfully!" << std::endl;
            } else {
                std::cerr << "Failed to open the file for writing!" << std::endl;
            }
        }
        printf("%s", result->text);
    }
    return 0;
}

// 手动运行时敲的 ulimit -HSn 102400 在 subprocess 里不会生效，这里自己设；
// 失败不影响主流程。
static void raise_fd_limit()
{
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) {
        return;
    }
    rlim_t want = 102400;
    if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < want) {
        want = rl.rlim_max;
    }
    if (rl.rlim_cur >= want) {
        return;
    }
    rl.rlim_cur = want;
    setrlimit(RLIMIT_NOFILE, &rl);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " model_path max_new_tokens max_context_len [--pipe] [--think]\n";
        return 1;
    }

    for (int i = 4; i < argc; i++) {
        string opt = argv[i];
        if (opt == "--pipe") {
            g_pipe = true;
        } else if (opt == "--think") {
            g_think = true;
        } else {
            std::cerr << "Unknown option: " << opt << "\n";
            return 1;
        }
    }
    if (g_pipe) {
        // 行缓冲：回答里的换行及时送到调用方，运行时日志也不会积在缓冲区里。
        setvbuf(stdout, NULL, _IOLBF, 0);
    }
    raise_fd_limit();

    signal(SIGINT, exit_handler);
    printf("rkllm init start\n");

    //设置参数及初始化
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = argv[1];

    //设置采样参数
    param.top_k = 1;
    param.top_p = 0.95;
    param.temperature = 0.8;
    param.repeat_penalty = 1.1;
    param.frequency_penalty = 0.0;
    param.presence_penalty = 0.0;

    param.max_new_tokens = std::atoi(argv[2]);
    param.max_context_len = std::atoi(argv[3]);
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;

    int ret = rkllm_init(&llmHandle, &param, callback);
    if (ret == 0){
        printf("rkllm init success\n");
    } else {
        printf("rkllm init failed\n");
        if (g_pipe) {
            printf("<<<INIT_FAILED>>>\n");
            fflush(stdout);
        }
        exit_handler(-1);
    }

    if (g_pipe) {
        // 这一行之后才是回答正文，调用方靠它区分初始化日志。
        printf("<<<READY>>>\n");
        fflush(stdout);
    }

    vector<string> pre_input;
    pre_input.push_back("现有一笼子，里面有鸡和兔子若干只，数一数，共有头14个，腿38条，求鸡和兔子各有多少只？");
    pre_input.push_back("有28位小朋友排成一行,从左边开始数第10位是学豆,从右边开始数他是第几位?");
    if (!g_pipe) {
        cout << "\n**********************可输入以下问题对应序号获取回答/或自定义输入********************\n"
             << endl;
        for (int i = 0; i < (int)pre_input.size(); i++)
        {
            cout << "[" << i << "] " << pre_input[i] << endl;
        }
        cout << "\n*************************************************************************\n"
             << endl;
    }

    RKLLMInput rkllm_input;
    memset(&rkllm_input, 0, sizeof(RKLLMInput));  // 将所有内容初始化为 0

    // 初始化 infer 参数结构体
    RKLLMInferParam rkllm_infer_params;
    memset(&rkllm_infer_params, 0, sizeof(RKLLMInferParam));  // 将所有内容初始化为 0

    // 1. 初始化并设置 LoRA 参数（如果需要使用 LoRA）
    // RKLLMLoraAdapter lora_adapter;
    // memset(&lora_adapter, 0, sizeof(RKLLMLoraAdapter));
    // lora_adapter.lora_adapter_path = "qwen0.5b_fp16_lora.rkllm";
    // lora_adapter.lora_adapter_name = "test";
    // lora_adapter.scale = 1.0;
    // ret = rkllm_load_lora(llmHandle, &lora_adapter);
    // if (ret != 0) {
    //     printf("\nload lora failed\n");
    // }

    // 加载第二个lora
    // lora_adapter.lora_adapter_path = "Qwen2-0.5B-Instruct-all-rank8-F16-LoRA.gguf";
    // lora_adapter.lora_adapter_name = "knowledge_old";
    // lora_adapter.scale = 1.0;
    // ret = rkllm_load_lora(llmHandle, &lora_adapter);
    // if (ret != 0) {
    //     printf("\nload lora failed\n");
    // }

    // RKLLMLoraParam lora_params;
    // lora_params.lora_adapter_name = "test";  // 指定用于推理的 lora 名称
    // rkllm_infer_params.lora_params = &lora_params;

    // 2. 初始化并设置 Prompt Cache 参数（如果需要使用 prompt cache）
    // RKLLMPromptCacheParam prompt_cache_params;
    // prompt_cache_params.save_prompt_cache = true;                  // 是否保存 prompt cache
    // prompt_cache_params.prompt_cache_path = "./prompt_cache.bin";  // 若需要保存prompt cache, 指定 cache 文件路径
    // rkllm_infer_params.prompt_cache_params = &prompt_cache_params;

    // rkllm_load_prompt_cache(llmHandle, "./prompt_cache.bin"); // 加载缓存的cache

    rkllm_infer_params.mode = RKLLM_INFER_GENERATE;
    // By default, the chat operates in single-turn mode (no context retention)
    // 0 means no history is retained, each query is independent
    rkllm_infer_params.keep_history = 0;

    //The model has a built-in chat template by default, which defines how prompts are formatted
    //for conversation. Users can modify this template using this function to customize the
    //system prompt, prefix, and postfix according to their needs.
    // rkllm_set_chat_template(llmHandle, "", "<｜User｜>", "<｜Assistant｜>");

    while (true)
    {
        std::string input_str;
        if (!g_pipe) {
            printf("\n");
            printf("user: ");
        }
        // 管道关闭（EOF）时干净退出，不能卡在 getline 上。
        if (!std::getline(std::cin, input_str))
        {
            break;
        }
        // exit / clear 都是 REPL 的交互命令；管道模式下它们只是普通输入，
        // 否则 ASR 或上游脚本恰好吐出 "exit" 就会把进程打死。管道用 EOF 收尾。
        if (!g_pipe && input_str == "exit")
        {
            break;
        }
        if (!g_pipe && input_str == "clear")
        {
            ret = rkllm_clear_kv_cache(llmHandle, 1, nullptr, nullptr);
            if (ret != 0)
            {
                printf("clear kv cache failed!\n");
            }
            continue;
        }
        if (g_pipe && input_str.empty())
        {
            // 空 prompt 不进模型，直接给一个空回答。
            printf("<<<END>>>\n");
            fflush(stdout);
            continue;
        }
        // 预置题替换只在 REPL 里做：管道模式下 ASR 识别出一个 "1" 不能被换成鸡兔同笼题。
        if (!g_pipe) {
            for (int i = 0; i < (int)pre_input.size(); i++)
            {
                if (input_str == to_string(i))
                {
                    input_str = pre_input[i];
                    cout << input_str << endl;
                }
            }
        }
        rkllm_input.input_type = RKLLM_INPUT_PROMPT;
        rkllm_input.role = "user";
        rkllm_input.enable_thinking = g_think;
        rkllm_input.prompt_input = (char *)input_str.c_str();
        if (!g_pipe) {
            printf("robot: ");
        } else {
            fflush(stdout);
        }

        g_status = 0;
        // 若要使用普通推理功能,则配置rkllm_infer_mode为RKLLM_INFER_GENERATE或不配置参数
        ret = rkllm_run(llmHandle, &rkllm_input, &rkllm_infer_params, NULL);
        if (g_pipe) {
            // 回答正文已经由回调打出去了，这里只补结束标记。
            if (g_status == 1 && ret == 0) {
                printf("\n<<<END>>>\n");
            } else {
                printf("\n<<<FAILED>>>\n");
            }
            fflush(stdout);
        }
    }
    rkllm_destroy(llmHandle);

    return 0;
}
