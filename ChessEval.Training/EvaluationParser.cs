using System.Globalization;

namespace ChessEval.Training;

public enum EvaluationKind { Centipawn, MatePositive, MateNegative, MateZero }

public readonly record struct EvaluationLabel(EvaluationKind Kind, int Value);

public static class EvaluationParser
{
    public static bool TryParse(string? text, out EvaluationLabel label)
    {
        label = default;
        if (string.IsNullOrWhiteSpace(text)) return false;
        text = text.Trim();
        if (int.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var cp))
        {
            label = new EvaluationLabel(EvaluationKind.Centipawn, cp);
            return true;
        }

        if (text.Length < 2 || text[0] != '#' ||
            !int.TryParse(text.AsSpan(1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var mate))
            return false;
        var kind = mate > 0 ? EvaluationKind.MatePositive : mate < 0 ? EvaluationKind.MateNegative : EvaluationKind.MateZero;
        label = new EvaluationLabel(kind, mate);
        return true;
    }
}
