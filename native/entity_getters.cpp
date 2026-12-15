// Linux/Clang 转译产物的独立试验。属性按原类型表选择，调用原实现。
#include "declarations.h"

namespace il2cxx {
namespace {
#define TYPE(name) using name = t_SabberStoneCore_2eModel_2eEntities_2e##name
TYPE(IEntity);
TYPE(IPlayable);
TYPE(Entity);
TYPE(Playable);
TYPE(Enchantment);
TYPE(Minion);
TYPE(Spell);
TYPE(Unknown);
TYPE(Hero);
TYPE(HeroPower);
TYPE(Weapon);
TYPE(BoardObject);
TYPE(Character);
TYPE(Controller);
#undef TYPE
using Game = t_SabberStoneCore_2eModel_2eGame;

template<class... Types>
struct Receivers {
    static bool accepts(t__type* type) {
        return ((type == &t__type_of<Types>::v__instance) || ...);
    }

    template<class I, size_t slot, auto method, class R, class... Args>
    static void check() {
        auto verify = []<class T>() {
            auto& type = t__type_of<T>::v__instance;
            auto* map = type.f_implementation(&t__type_of<I>::v__instance);
            auto original = &f__method<I, slot, T, decltype(method), method, R, Args...>;
            if (!map || map->first[slot] != reinterpret_cast<void*>(original))
                throw std::runtime_error("实体属性分派与原生类型表不一致");
        };
        (verify.template operator()<Types>(), ...);
    }
};

using Cards = Receivers<Minion, Spell, Unknown, Hero, HeroPower, Weapon, BoardObject>;
using Actors = Receivers<Minion, Spell, Unknown, Hero, HeroPower, Weapon, BoardObject, Controller, Game>;
using Buff = Receivers<Enchantment>;

template<class I, size_t slot, class R, class... Args>
R fallback(t__object* self, Args... args, void** site) {
    auto fn = f__implementation<I>(self)->first[slot];
    return reinterpret_cast<R(*)(t__object*, Args..., void**)>(fn)(self, args..., site);
}

#define GET(owner, prop) f_t_SabberStoneCore_2eModel_2eEntities_2e##owner##__get_5f##prop
#define PROPERTIES(X) \
    X(IEntity, Actors, Entity, 0, Id) \
    X(IEntity, Actors, Entity, 1, Game) \
    X(IEntity, Actors, Entity, 3, Card) \
    X(IEntity, Actors, Entity, 5, Controller) \
    X(IEntity, Actors, Entity, 7, Zone) \
    X(IEntity, Actors, Entity, 13, AuraEffects) \
    X(IEntity, Actors, Entity, 15, NativeTags) \
    X(IEntity, Actors, Entity, 16, AppliedEnchantments) \
    X(IPlayable, Cards, Playable, 14, ZonePosition) \
    X(IPlayable, Cards, Playable, 26, ChooseOnePlayables) \
    X(IPlayable, Cards, Entity, 29, OrderOfPlay) \
    X(IPlayable, Cards, Playable, 32, OngoingEffect) \
    X(IPlayable, Cards, Playable, 34, ActivatedTrigger)
#define RESULT(owner, prop) decltype(GET(owner, prop)(static_cast<owner*>(nullptr)))
using Characters = Receivers<Minion, Hero>;
using Others = Receivers<Spell, Unknown, HeroPower, Weapon, BoardObject>;

void check_bindings() {
#define CHECK(I, Group, Base, slot, prop) \
    Group::check<I, slot, GET(Base, prop), RESULT(Base, prop)>(); \
    Buff::check<I, slot, GET(Enchantment, prop), RESULT(Base, prop)>();
    PROPERTIES(CHECK)
#undef CHECK
    Characters::check<IEntity, 9, GET(Character, Item), int32_t, int32_t>();
    Others::check<IEntity, 9, GET(Playable, Item), int32_t, int32_t>();
    Receivers<Controller>::check<IEntity, 9, GET(Controller, Item), int32_t, int32_t>();
    Receivers<Game>::check<IEntity, 9, GET(Entity, Item), int32_t, int32_t>();
    Buff::check<IEntity, 9, GET(Enchantment, Item), int32_t, int32_t>();
}
}

// 同一签名的独立入口仅在试验二进制中替换弱模板，其他接口保持原状。
template<class I, size_t slot, class R, class... Args>
R f__direct(t__object*, Args..., void**);

#define DIRECT(I, Group, Base, slot, prop) \
    template<> RESULT(Base, prop) f__direct<I, slot, RESULT(Base, prop)>(t__object* self, void** site) { \
        auto type = self->f_type(); \
        if (Group::accepts(type)) return GET(Base, prop)(static_cast<Base*>(self)); \
        if (Buff::accepts(type)) return GET(Enchantment, prop)(static_cast<Enchantment*>(self)); \
        return fallback<I, slot, RESULT(Base, prop)>(self, site); \
    }
PROPERTIES(DIRECT)

template<> int32_t f__direct<IEntity, 9, int32_t, int32_t>(t__object* self, int32_t tag, void** site) {
    auto type = self->f_type();
    if (Characters::accepts(type)) return GET(Character, Item)(static_cast<Character*>(self), tag);
    if (Others::accepts(type)) return GET(Playable, Item)(static_cast<Playable*>(self), tag);
    if (Receivers<Controller>::accepts(type)) return GET(Controller, Item)(static_cast<Controller*>(self), tag);
    if (Receivers<Game>::accepts(type)) return GET(Entity, Item)(static_cast<Game*>(self), tag);
    if (Buff::accepts(type)) return GET(Enchantment, Item)(static_cast<Enchantment*>(self), tag);
    return fallback<IEntity, 9, int32_t, int32_t>(self, tag, site);
}

extern "C" int __real_main(int, char**);
extern "C" int __wrap_main(int argc, char** argv) {
    check_bindings();
    std::fprintf(stderr, "实体属性直接分派已核对 130 个绑定\n");
    return __real_main(argc, argv);
}
}
