using System.Collections.Generic;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Unlocks;

namespace STS2_MCP;

// A seeded embark starts the run the way the headless host does: the seed as given,
// the default acts, everything unlocked. Normal runs are untouched.
public static class ReplayStart
{
    private static bool _active;

    public static void Arm(NCharacterSelectScreen charSelect, string seed)
    {
        NGame.Instance!.DebugSeedOverride = seed;
        _active = true;
    }

    [HarmonyPatch(typeof(SaveManager), nameof(SaveManager.GenerateUnlockStateFromProgress))]
    public static class AllUnlocked
    {
        public static bool Prefix(ref UnlockState __result)
        {
            if (!_active)
                return true;
            __result = UnlockState.all;
            return false;
        }
    }

    [HarmonyPatch(typeof(ActModel), nameof(ActModel.GetRandomList))]
    public static class DefaultActs
    {
        public static bool Prefix(ref IEnumerable<ActModel> __result)
        {
            if (!_active)
                return true;
            __result = ActModel.GetDefaultList();
            return false;
        }
    }

    [HarmonyPatch(typeof(NGame), nameof(NGame.StartNewSingleplayerRun))]
    public static class Disarm
    {
        public static void Postfix()
        {
            _active = false;
            NGame.Instance!.DebugSeedOverride = null;
        }
    }
}
