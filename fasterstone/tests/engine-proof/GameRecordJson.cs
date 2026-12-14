using HsSim;
using System.Text.Json.Serialization;

[JsonSerializable(typeof(GameRecord))]
[JsonSerializable(typeof(SabberStoneCore.Model.OfflinePoolAdmission.Report))]
internal sealed partial class GameRecordJson : JsonSerializerContext { }
