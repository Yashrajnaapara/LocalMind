#include <jni.h>

#include "llama.h"

#ifndef NDEBUG
#include <android/log.h>
#define LM_LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, "LocalMindLlama", __VA_ARGS__)
#else
#define LM_LOGD(...) ((void) 0)
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kContextSize = 2048;
constexpr int32_t kMaxGenerationTokens = 256;
constexpr size_t kMaxPromptBytes = 256 * 1024;

std::mutex g_inference_mutex;
std::once_flag g_backend_once;
#ifndef NDEBUG
bool g_detailed_token_diagnostics_emitted = false;
#endif
llama_model * g_model = nullptr;
llama_context * g_context = nullptr;
std::string g_model_path;

const char * kSystemPrompt =
        "You are LocalMind, an offline educational tutor for NCERT learning. "
        "Answer in the same language as the student's question. "
        "Explain clearly and accurately. If you do not know, say so.";

void throwJavaException(JNIEnv * env, const std::string & message) {
    jclass exception_class = env->FindClass("java/lang/IllegalStateException");
    if (exception_class != nullptr) {
        env->ThrowNew(exception_class, message.c_str());
        env->DeleteLocalRef(exception_class);
    }
}

void appendUtf8(std::string & output, uint32_t code_point) {
    if (code_point <= 0x7f) {
        output.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7ff) {
        output.push_back(static_cast<char>(0xc0 | (code_point >> 6)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else if (code_point <= 0xffff) {
        output.push_back(static_cast<char>(0xe0 | (code_point >> 12)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else {
        output.push_back(static_cast<char>(0xf0 | (code_point >> 18)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    }
}

std::string jstringToUtf8(JNIEnv * env, jstring value) {
    if (value == nullptr) {
        throw std::runtime_error("A required text value was empty.");
    }

    const jsize length = env->GetStringLength(value);
    const jchar * chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) {
        throw std::runtime_error("Could not read text from the Android application.");
    }

    std::string output;
    output.reserve(static_cast<size_t>(length) * 3);
    for (jsize index = 0; index < length; ++index) {
        uint32_t code_point = chars[index];
        if (code_point >= 0xd800 && code_point <= 0xdbff &&
            index + 1 < length &&
            chars[index + 1] >= 0xdc00 && chars[index + 1] <= 0xdfff) {
            const uint32_t high = code_point - 0xd800;
            const uint32_t low = chars[++index] - 0xdc00;
            code_point = 0x10000 + (high << 10) + low;
        } else if (code_point >= 0xd800 && code_point <= 0xdfff) {
            code_point = 0xfffd;
        }
        appendUtf8(output, code_point);
    }

    env->ReleaseStringChars(value, chars);
    return output;
}

jstring utf8ToJstring(JNIEnv * env, const std::string & input) {
    std::vector<jchar> utf16;
    utf16.reserve(input.size());

    size_t index = 0;
    while (index < input.size()) {
        const uint8_t first = static_cast<uint8_t>(input[index]);
        uint32_t code_point = 0xfffd;
        size_t width = 1;

        if (first <= 0x7f) {
            code_point = first;
        } else if ((first & 0xe0) == 0xc0 && index + 1 < input.size()) {
            const uint8_t b1 = static_cast<uint8_t>(input[index + 1]);
            if ((b1 & 0xc0) == 0x80) {
                code_point = ((first & 0x1f) << 6) | (b1 & 0x3f);
                width = 2;
                if (code_point < 0x80) code_point = 0xfffd;
            }
        } else if ((first & 0xf0) == 0xe0 && index + 2 < input.size()) {
            const uint8_t b1 = static_cast<uint8_t>(input[index + 1]);
            const uint8_t b2 = static_cast<uint8_t>(input[index + 2]);
            if ((b1 & 0xc0) == 0x80 && (b2 & 0xc0) == 0x80) {
                code_point = ((first & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
                width = 3;
                if (code_point < 0x800 || (code_point >= 0xd800 && code_point <= 0xdfff)) {
                    code_point = 0xfffd;
                }
            }
        } else if ((first & 0xf8) == 0xf0 && index + 3 < input.size()) {
            const uint8_t b1 = static_cast<uint8_t>(input[index + 1]);
            const uint8_t b2 = static_cast<uint8_t>(input[index + 2]);
            const uint8_t b3 = static_cast<uint8_t>(input[index + 3]);
            if ((b1 & 0xc0) == 0x80 && (b2 & 0xc0) == 0x80 && (b3 & 0xc0) == 0x80) {
                code_point = ((first & 0x07) << 18) | ((b1 & 0x3f) << 12) |
                             ((b2 & 0x3f) << 6) | (b3 & 0x3f);
                width = 4;
                if (code_point < 0x10000 || code_point > 0x10ffff) code_point = 0xfffd;
            }
        }

        index += width;
        if (code_point <= 0xffff) {
            utf16.push_back(static_cast<jchar>(code_point));
        } else {
            code_point -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xd800 + (code_point >> 10)));
            utf16.push_back(static_cast<jchar>(0xdc00 + (code_point & 0x3ff)));
        }
    }

    if (utf16.size() > static_cast<size_t>(INT_MAX)) {
        throw std::runtime_error("Generated response is too long to return to Android.");
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

void releaseModelLocked() {
    if (g_context != nullptr) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_model_path.clear();
}

llama_context * createInferenceContext(llama_model * model) {
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = kContextSize;
    context_params.n_batch = kContextSize;
    context_params.n_ubatch = 512;
    const int hardware_threads = static_cast<int>(std::thread::hardware_concurrency());
    context_params.n_threads = std::max(1, std::min(4, hardware_threads == 0 ? 4 : hardware_threads));
    context_params.n_threads_batch = context_params.n_threads;
    return llama_init_from_model(model, context_params);
}

void ensureModelLoadedLocked(const std::string & model_path) {
    if (model_path.empty()) {
        throw std::runtime_error("The Gemma model path is empty.");
    }
    if (g_model != nullptr && g_context != nullptr && g_model_path == model_path) {
        return;
    }

    releaseModelLocked();
    std::call_once(g_backend_once, [] { llama_backend_init(); });

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == nullptr) {
        throw std::runtime_error(
                "llama.cpp could not load the Gemma GGUF. Check that the imported file is complete and supported.");
    }

    llama_context * context = createInferenceContext(model);
    if (context == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("llama.cpp loaded the model but could not allocate its inference context.");
    }

    g_model = model;
    g_context = context;
    g_model_path = model_path;
}

void validateAndCacheModelLocked(
        const std::string & staged_path,
        const std::string & installed_path) {
    if (staged_path.empty() || installed_path.empty()) {
        throw std::runtime_error("The staged or installed Gemma model path is empty.");
    }

    releaseModelLocked();
    std::call_once(g_backend_once, [] { llama_backend_init(); });

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(staged_path.c_str(), model_params);
    if (model == nullptr) {
        throw std::runtime_error(
                "llama.cpp could not load the selected GGUF model. The file may be incomplete or unsupported.");
    }

    char architecture[128] = {};
    if (llama_model_meta_val_str(
                model, "general.architecture", architecture, sizeof(architecture)) < 0 ||
        std::string(architecture) != "gemma2") {
        llama_model_free(model);
        throw std::runtime_error("The selected GGUF is not a supported Gemma 2 model.");
    }

    const char * chat_template = llama_model_chat_template(model, nullptr);
    if (chat_template == nullptr || chat_template[0] == '\0') {
        llama_model_free(model);
        throw std::runtime_error("The Gemma 2 GGUF does not provide a chat template.");
    }

    llama_context * context = createInferenceContext(model);
    if (context == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("llama.cpp loaded the Gemma 2 model but could not allocate its inference context.");
    }

    g_model = model;
    g_context = context;
    // The staged file is atomically promoted to this path immediately after validation.
    g_model_path = installed_path;
}

std::string applyModelChatTemplate(const std::string & user_text, bool * used_system_fallback) {
    if (used_system_fallback != nullptr) {
        *used_system_fallback = false;
    }
    const char * chat_template = llama_model_chat_template(g_model, nullptr);
    if (chat_template == nullptr || chat_template[0] == '\0') {
        LM_LOGD("chat template available=false");
        throw std::runtime_error("The GGUF does not provide a Gemma chat template.");
    }
    LM_LOGD("chat template available=true length=%zu template=%.*s",
            std::char_traits<char>::length(chat_template), 768, chat_template);

    const std::string system_text(kSystemPrompt);
    const llama_chat_message messages[] = {
            {"system", system_text.c_str()},
            {"user", user_text.c_str()},
    };

    const size_t initial_size = (system_text.size() + user_text.size()) * 2 + 1024;
    if (initial_size > static_cast<size_t>(INT_MAX)) {
        throw std::runtime_error("The question is too long to format.");
    }
    std::vector<char> formatted(initial_size);
    LM_LOGD("applying chat template with message_count=2 add_assistant_prefix=true");
    int32_t formatted_size = llama_chat_apply_template(
            chat_template, messages, 2, true, formatted.data(), static_cast<int32_t>(formatted.size()));
    if (formatted_size < 0) {
        LM_LOGD("system role rejected; retrying Gemma user/model layout with message_count=1");
        if (used_system_fallback != nullptr) {
            *used_system_fallback = true;
        }
        const std::string combined_user_text = system_text + "\n\n" + user_text;
        const llama_chat_message gemma_messages[] = {
                {"user", combined_user_text.c_str()},
        };
        formatted_size = llama_chat_apply_template(
                chat_template, gemma_messages, 1, true,
                formatted.data(), static_cast<int32_t>(formatted.size()));
    }

    if (formatted_size < 0) {
        throw std::runtime_error("llama.cpp could not apply the GGUF chat template.");
    }
    if (static_cast<size_t>(formatted_size) >= formatted.size()) {
        formatted.resize(static_cast<size_t>(formatted_size) + 1);
        // Retry with Gemma's user/model-compatible role layout for this GGUF.
        if (used_system_fallback != nullptr) {
            *used_system_fallback = true;
        }
        const std::string combined_user_text = system_text + "\n\n" + user_text;
        const llama_chat_message gemma_messages[] = {
                {"user", combined_user_text.c_str()},
        };
        formatted_size = llama_chat_apply_template(
                chat_template, gemma_messages, 1, true,
                formatted.data(), static_cast<int32_t>(formatted.size()));
        if (formatted_size < 0 || static_cast<size_t>(formatted_size) >= formatted.size()) {
            throw std::runtime_error("Could not format the question with the GGUF chat template.");
        }
    }

    return std::string(formatted.data(), static_cast<size_t>(formatted_size));
}

std::vector<llama_token> tokenizePrompt(const llama_vocab * vocab, const std::string & prompt) {
    if (prompt.size() > static_cast<size_t>(INT_MAX)) {
        throw std::runtime_error("The formatted question is too long to tokenize.");
    }

    std::vector<llama_token> tokens(prompt.size() + 8);
    int32_t token_count = llama_tokenize(
            vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            false,
            true);

    if (token_count < 0) {
        if (token_count == INT_MIN) {
            throw std::runtime_error("The formatted question exceeds the tokenizer's size limit.");
        }
        tokens.resize(static_cast<size_t>(-token_count));
        token_count = llama_tokenize(
                vocab,
                prompt.c_str(),
                static_cast<int32_t>(prompt.size()),
                tokens.data(),
                static_cast<int32_t>(tokens.size()),
                false,
                true);
    }
    if (token_count < 0 || static_cast<size_t>(token_count) > tokens.size()) {
        throw std::runtime_error("Could not tokenize the formatted question.");
    }

    tokens.resize(static_cast<size_t>(token_count));
    return tokens;
}

std::string tokenToUtf8(const llama_vocab * vocab, llama_token token, bool render_special = false) {
    std::vector<char> piece(256);
    int32_t piece_size = llama_token_to_piece(
            vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, render_special);
    if (piece_size < 0) {
        if (piece_size == INT_MIN) {
            throw std::runtime_error("A generated token could not be converted to text.");
        }
        piece.resize(static_cast<size_t>(-piece_size));
        piece_size = llama_token_to_piece(
                vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, render_special);
    }
    if (piece_size < 0 || static_cast<size_t>(piece_size) > piece.size()) {
        throw std::runtime_error("A generated token could not be converted to text.");
    }
    return std::string(piece.data(), static_cast<size_t>(piece_size));
}

std::string generateLocked(const std::string & user_text) {
    if (user_text.empty()) {
        throw std::runtime_error("Enter a question before sending.");
    }
    if (user_text.size() > kMaxPromptBytes) {
        throw std::runtime_error("The question is too long. Shorten it and try again.");
    }

#ifndef NDEBUG
    const bool log_token_diagnostics = !g_detailed_token_diagnostics_emitted;
    g_detailed_token_diagnostics_emitted = true;
#else
    const bool log_token_diagnostics = false;
#endif
    bool used_system_fallback = false;
    const std::string formatted_prompt = applyModelChatTemplate(user_text, &used_system_fallback);
    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    if (log_token_diagnostics) {
        static const std::string kGemmaAssistantPrefix = "<start_of_turn>model\n";
        const bool has_expected_prefix =
                formatted_prompt.size() >= kGemmaAssistantPrefix.size() &&
                formatted_prompt.compare(
                        formatted_prompt.size() - kGemmaAssistantPrefix.size(),
                        kGemmaAssistantPrefix.size(),
                        kGemmaAssistantPrefix) == 0;
        LM_LOGD("detailed diagnostics: system_fallback=%d gemma_assistant_prefix=%d",
                used_system_fallback ? 1 : 0, has_expected_prefix ? 1 : 0);
    }
    std::vector<llama_token> prompt_tokens = tokenizePrompt(vocab, formatted_prompt);
    if (prompt_tokens.empty()) {
        throw std::runtime_error("The question produced no model tokens.");
    }
    LM_LOGD("formatted prompt token_count=%zu", prompt_tokens.size());
    if (log_token_diagnostics) {
        const size_t first_prompt_token = prompt_tokens.size() > 8 ? prompt_tokens.size() - 8 : 0;
        for (size_t i = first_prompt_token; i < prompt_tokens.size(); ++i) {
            const std::string piece = tokenToUtf8(vocab, prompt_tokens[i], true);
            LM_LOGD("final prompt token[%zu] id=%d piece=[%s]",
                    i, prompt_tokens[i], piece.c_str());
        }
    }
    const size_t prompt_log_count = std::min<size_t>(4, prompt_tokens.size());
    for (size_t i = 0; i < prompt_log_count; ++i) {
        LM_LOGD("prompt token[%zu]=%d control=%d", i, prompt_tokens[i],
                llama_vocab_is_control(vocab, prompt_tokens[i]) ? 1 : 0);
    }
    const size_t prompt_tail_start = prompt_tokens.size() > 4 ? prompt_tokens.size() - 4 : 0;
    for (size_t i = prompt_tail_start; i < prompt_tokens.size(); ++i) {
        LM_LOGD("prompt tail token[%zu]=%d control=%d", i, prompt_tokens[i],
                llama_vocab_is_control(vocab, prompt_tokens[i]) ? 1 : 0);
    }

    const uint32_t context_size = llama_n_ctx(g_context);
    if (context_size <= static_cast<uint32_t>(kMaxGenerationTokens) ||
        prompt_tokens.size() > context_size - static_cast<uint32_t>(kMaxGenerationTokens)) {
        throw std::runtime_error("The question is too long for Gemma's current context. Shorten it and try again.");
    }

    llama_memory_clear(llama_get_memory(g_context), true);
    llama_batch batch = llama_batch_get_one(
            prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()));
    if (llama_decode(g_context, batch) != 0) {
        throw std::runtime_error("Gemma could not evaluate the question. Try a shorter prompt.");
    }

    llama_sampler * sampler_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (sampler_chain == nullptr) {
        throw std::runtime_error("Could not create the Gemma sampler.");
    }
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            sampler_chain, &llama_sampler_free);

    const auto add_sampler = [&sampler_chain](llama_sampler * item) {
        if (item == nullptr) {
            throw std::runtime_error("Could not initialize a Gemma sampling setting.");
        }
        llama_sampler_chain_add(sampler_chain, item);
    };
    add_sampler(llama_sampler_init_penalties(64, 1.08f, 0.0f, 0.0f));
    add_sampler(llama_sampler_init_top_p(0.85f, 1));
    add_sampler(llama_sampler_init_temp(0.4f));
    add_sampler(llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string response;
    response.reserve(2048);
    int32_t generated_token_count = 0;
    const char * stop_reason = "generation_limit";
    for (int32_t index = 0; index < kMaxGenerationTokens; ++index) {
        const llama_token token = llama_sampler_sample(sampler.get(), g_context, -1);
        if (token == LLAMA_TOKEN_NULL) {
            throw std::runtime_error("Gemma could not select the next token.");
        }
        const bool is_control = llama_vocab_is_control(vocab, token);
        if (index < 8) {
            LM_LOGD("generated token[%d]=%d control=%d eog=%d",
                    index, token, is_control ? 1 : 0,
                    llama_vocab_is_eog(vocab, token) ? 1 : 0);
        }
        if (log_token_diagnostics && index < 12) {
            const std::string piece = tokenToUtf8(vocab, token, true);
            LM_LOGD("generated detail token[%d] id=%d piece=[%s]",
                    index, token, piece.c_str());
        }
        if (llama_vocab_is_eog(vocab, token)) {
            stop_reason = "eog";
            break;
        }
        ++generated_token_count;

        if (!is_control) {
            response += tokenToUtf8(vocab, token);
        }
        if (index + 1 == kMaxGenerationTokens) {
            break;
        }

        llama_token next_token = token;
        batch = llama_batch_get_one(&next_token, 1);
        if (llama_decode(g_context, batch) != 0) {
            stop_reason = "decode_error";
            LM_LOGD("generation stopped after decode error at token_count=%d", generated_token_count);
            throw std::runtime_error("Gemma stopped while generating the response.");
        }
    }
    LM_LOGD("generation token_count=%d stop_reason=%s", generated_token_count, stop_reason);

    if (response.empty()) {
        throw std::runtime_error("Gemma returned an empty response.");
    }
    return response;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_example_localmind_LlamaBridge_generate(
        JNIEnv * env,
        jobject /* this */,
        jstring prompt_,
        jstring model_path_) {
    try {
        const std::string prompt = jstringToUtf8(env, prompt_);
        const std::string model_path = jstringToUtf8(env, model_path_);

        std::lock_guard<std::mutex> lock(g_inference_mutex);
        ensureModelLoadedLocked(model_path);
        return utf8ToJstring(env, generateLocked(prompt));
    } catch (const std::exception & exception) {
        throwJavaException(env, exception.what());
        return nullptr;
    } catch (...) {
        throwJavaException(env, "An unexpected native inference error occurred.");
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_com_example_localmind_LlamaBridge_validateModelForInstall(
        JNIEnv * env,
        jobject /* this */,
        jstring staged_path_,
        jstring installed_path_) {
    try {
        const std::string staged_path = jstringToUtf8(env, staged_path_);
        const std::string installed_path = jstringToUtf8(env, installed_path_);

        std::lock_guard<std::mutex> lock(g_inference_mutex);
        validateAndCacheModelLocked(staged_path, installed_path);
    } catch (const std::exception & exception) {
        throwJavaException(env, exception.what());
    } catch (...) {
        throwJavaException(env, "An unexpected native model validation error occurred.");
    }
}

JNIEXPORT void JNICALL
Java_com_example_localmind_LlamaBridge_unloadModel(JNIEnv * /* env */, jobject /* this */) {
    std::lock_guard<std::mutex> lock(g_inference_mutex);
    releaseModelLocked();
}

} // extern "C"
