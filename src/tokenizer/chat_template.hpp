#pragma once

#include <string>
#include <vector>

namespace helios {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct Gemma4ChatOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = false;
    // The marks, from the HNF when it carries them (chat_* properties); these are Gemma 4's.
    std::string bos = "<bos>";
    std::string turn_open = "<|turn>", turn_close = "<turn|>";
    std::string model_role = "model";
    // What the template writes after "<|turn>model\n" (chat_assistant_*): nothing in the
    // E2B/E4B; an empty thought, "<|channel>thought\n<channel|>", in the 12B without thinking.
    std::string assistant_start;
};

// Text-only subset of Google's canonical Gemma 4 template.  Media and tool
// calls belong to the later multimodal/tooling phases; normal system, user and
// assistant history is formatted byte-for-byte like chat_template.jinja.
std::string format_gemma4_chat(
    const std::vector<ChatMessage>& messages,
    const Gemma4ChatOptions& options = {});

}  // namespace helios
