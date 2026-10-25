// whisper_context_params is passed by value; ctypes can't build it portably, so init goes through C.
#include "whisper.h"

struct whisper_context * qs_init(const char * path, int flash_attn) {
    struct whisper_context_params p = whisper_context_default_params();
    p.use_gpu = 1;
    p.flash_attn = flash_attn;
    return whisper_init_from_file_with_params(path, p);
}
