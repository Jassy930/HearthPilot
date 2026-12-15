// 异常字段布局由目标引擎的预编译头给出。
#include "declarations.h"
#include <unistd.h>

extern "C" bool report_search_throw(void* exception, unsigned long current) {
    using namespace il2cxx;
    auto object = *static_cast<t__object**>(exception);
    if (!object || !current) return false;
    auto type = object->f_type();
    if (!type) return false;
    auto name = type->v__display_name;
    if (name != u"SimulationFailureException" && name != u"System.NotSupportedException") return false;
    while (type && type->v__full_name != u"System.Exception") type = type->v__base;
    if (!type) return false;
    auto error = static_cast<t_System_2eException*>(object);
    if (!error->v__5fstackTraceString ||
        f__string_view(error->v__5fstackTraceString).find(u"ChooseGumbelSearch") == std::u16string_view::npos) return false;
    const char* kind = "simulation";
    if (name == u"System.NotSupportedException") {
        if (!error->v__5fmessage || !f__string_view(error->v__5fmessage).starts_with(u"Private historical ")) return false;
        kind = "private";
    } else if (error->v__5finnerException) {
        // 只记录包装后的失败一次，不把同一原因的两次 throw 算作两次失败。
        error = error->v__5finnerException;
    }

    // 只输出异常类型和最靠近原因的几个方法名，不记录消息、牌号或输入数据。
    char line[1024];
    int n = std::snprintf(line, sizeof(line), "HP_SEARCH %lu %s ", current, kind);
    auto append = [&](std::u16string_view s) {
        for (auto ch : s) {
            if (n == sizeof(line) - 1) return;
            line[n++] = ch > 32 && ch < 127 ? static_cast<char>(ch) : '_';
        }
    };
    append(error->f_type()->v__display_name);
    if (error->v__5fstackTraceString) {
        auto stack = f__string_view(error->v__5fstackTraceString);
        for (int i = 0; i < 4; ++i) {
            auto start = stack.find(u"at ");
            if (start == stack.npos) break;
            stack.remove_prefix(start + 3);
            auto end = stack.find_first_of(u"\r\n");
            append(u"/");
            append(stack.substr(0, end));
            if (end == stack.npos) break;
            stack.remove_prefix(end);
        }
    }
    line[n++] = '\n';
    (void)!write(STDERR_FILENO, line, n);
    return true;
}
