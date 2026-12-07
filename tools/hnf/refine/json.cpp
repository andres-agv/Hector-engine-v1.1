#include "json.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace helios::refine {

void JsonParser::space() { while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_; }
void JsonParser::fail() { throw std::runtime_error("JSON mal formado cerca de " + std::to_string(i_)); }
char JsonParser::peek() { space(); if (i_ >= s_.size()) fail(); return s_[i_]; }
void JsonParser::expect(char c) { if (peek() != c) fail(); ++i_; }
std::string JsonParser::str() {
    expect('"');
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
        char c = s_[i_++];
        if (c != '\\') { out += c; continue; }
        if (i_ >= s_.size()) fail();
        c = s_[i_++];
        switch (c) {
            case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
            case 'b': out += '\b'; break; case 'f': out += '\f'; break;
            case 'u': {
                if (i_ + 4 > s_.size()) fail();
                const unsigned code = unsigned(std::stoul(s_.substr(i_, 4), nullptr, 16));
                i_ += 4;
                if (code < 0x80) out += char(code);
                else if (code < 0x800) { out += char(0xC0 | (code >> 6)); out += char(0x80 | (code & 63)); }
                else { out += char(0xE0 | (code >> 12)); out += char(0x80 | ((code >> 6) & 63)); out += char(0x80 | (code & 63)); }
                break;
            }
            default: out += c;
        }
    }
    if (i_ >= s_.size()) fail();
    ++i_;
    return out;
}
Json JsonParser::value() {
    Json v;
    const char c = peek();
    if (c == '{') {
        v.type = Json::Object; ++i_;
        if (peek() == '}') { ++i_; return v; }
        for (;;) {
            std::string key = str();
            expect(':');
            v.object.emplace_back(std::move(key), value());
            if (peek() == ',') { ++i_; continue; }
            expect('}'); return v;
        }
    }
    if (c == '[') {
        v.type = Json::Array; ++i_;
        if (peek() == ']') { ++i_; return v; }
        for (;;) {
            v.array.push_back(value());
            if (peek() == ',') { ++i_; continue; }
            expect(']'); return v;
        }
    }
    if (c == '"') { v.type = Json::String; v.string = str(); return v; }
    if (s_.compare(i_, 4, "true") == 0) { v.type = Json::Bool; v.boolean = true; i_ += 4; return v; }
    if (s_.compare(i_, 5, "false") == 0) { v.type = Json::Bool; i_ += 5; return v; }
    if (s_.compare(i_, 4, "null") == 0) { i_ += 4; return v; }
    char* end = nullptr;
    v.type = Json::Number;
    v.number = std::strtod(s_.c_str() + i_, &end);
    if (end == s_.c_str() + i_) fail();
    i_ = size_t(end - s_.c_str());
    return v;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("no abro " + path.string());
    std::stringstream s; s << f.rdbuf(); return s.str();
}

}  // namespace helios::refine
