// 只替代对象和属性，分派模板由测试驱动从目标工程提取。
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string_view>

namespace il2cxx {
struct t__type {
    std::u16string_view v__full_name;
    std::map<t__type*, std::pair<void**, void**>> v__interface_to_methods;
    auto* f_implementation(t__type* interface) {
        auto it = v__interface_to_methods.find(interface);
        return it == v__interface_to_methods.end() ? nullptr : &it->second;
    }
};
template<class T> struct t__type_of { static inline t__type v__instance; };
struct t__object {
    t__type* type;
    int value;
    t__type* f_type() { return type; }
};

#define T(name) t_SabberStoneCore_2eModel_2eEntities_2e##name
struct T(IEntity) {};
struct T(IPlayable) {};
struct T(Entity) : t__object {};
struct T(Playable) : T(Entity) {};
struct T(Character) : T(Playable) {};
struct T(Minion) : T(Character) {};
struct T(Hero) : T(Character) {};
struct T(Spell) : T(Playable) {};
struct T(Unknown) : T(Playable) {};
struct T(Weapon) : T(Playable) {};
struct T(HeroPower) : T(Playable) {};
struct T(BoardObject) : T(Playable) {};
struct T(Controller) : T(Entity) {};
struct T(Enchantment) : t__object {};
struct t_SabberStoneCore_2eModel_2eGame : T(Entity) {};

#define ATTR(owner, prop) int f_t_SabberStoneCore_2eModel_2eEntities_2e##owner##__get_5f##prop(T(owner)* p) { \
    if (p->value < 0) throw std::range_error("getter"); \
    return p->value; \
}
#define BOTH(owner, prop) ATTR(owner, prop) ATTR(Enchantment, prop)
BOTH(Entity, Id)
BOTH(Entity, Game)
BOTH(Entity, Card)
BOTH(Entity, Controller)
BOTH(Entity, Zone)
BOTH(Entity, AuraEffects)
BOTH(Entity, NativeTags)
BOTH(Entity, AppliedEnchantments)
BOTH(Playable, ZonePosition)
BOTH(Playable, ChooseOnePlayables)
BOTH(Entity, OrderOfPlay)
BOTH(Playable, OngoingEffect)
BOTH(Playable, ActivatedTrigger)
#define ITEM(owner, offset) int f_t_SabberStoneCore_2eModel_2eEntities_2e##owner##__get_5fItem(T(owner)* p, int tag) { \
    return p->value + tag + offset; \
}
ITEM(Character, 10)
ITEM(Playable, 20)
ITEM(Controller, 30)
ITEM(Entity, 40)
ITEM(Enchantment, 50)
#undef T
}

#include "entity_getters.cpp"

extern "C" int __real_main(int, char**) { return 0; }

int main() {
    using namespace il2cxx;
    auto& iface = t__type_of<IEntity>::v__instance;
    iface.v__full_name = u"IEntity";
    Minion m{};
    m.type = &t__type_of<Minion>::v__instance;
    m.value = 3;
    auto id = f__direct<IEntity, 0, int>;
    auto item = f__direct<IEntity, 9, int, int>;
    void* site = nullptr;
    assert(id(&m, &site) == 3 && item(&m, -5, &site) == 8);
    auto verify_item = [&]<class T>(int expected) {
        T p{};
        p.type = &t__type_of<T>::v__instance;
        p.value = 17;
        assert(item(&p, -17, &site) == expected);
    };
    verify_item.operator()<Spell>(20);
    verify_item.operator()<Controller>(30);
    verify_item.operator()<Game>(40);
    verify_item.operator()<Enchantment>(50);
    m.value = 4;
    auto zone = f__direct<IPlayable, 14, int>;
    assert(id(&m, &site) == 4 && zone(&m, &site) == 4);
    m.value = -1;
    try { id(&m, &site); assert(false); }
    catch (const std::range_error& e) { assert(std::string_view(e.what()) == "getter"); }

    t__type other{u"Other"};
    t__object x{&other, 5};
    try { id(&x, &site); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string_view(e.what()) == "Missing interface IEntity on Other"); }
    void* table[10]{};
    table[0] = reinterpret_cast<void*>(+[](t__object* p, void**) { return p->value + 1; });
    table[9] = reinterpret_cast<void*>(+[](t__object*, int tag, void**) -> int { throw tag; });
    other.v__interface_to_methods[&iface].first = table;
    void* orig = nullptr;
    auto original = f__invoke<IEntity, 0, int>;
    assert(id(&x, &site) == 6 && original(&x, &orig) == 6);
    assert(orig == table[0] && !site);
    try { item(&x, -13, &site); assert(false); }
    catch (int tag) { assert(tag == -13); }

    void* known[1] = {table[0]};
    m.type->v__interface_to_methods[&iface].first = known;
    auto check = Receivers<Minion>::check<IEntity, 0, GET(Entity, Id), int>;
    try { check(); assert(false); }
    catch (const std::runtime_error&) {}
    known[0] = reinterpret_cast<void*>(&f__method<IEntity, 0, Minion, decltype(&GET(Entity, Id)), GET(Entity, Id), int>);
    check();
    m.value = 7;
    assert(id(&m, &site) == 7 && original(&m, &orig) == 7);
    assert(id(&x, &site) == 6);
}
