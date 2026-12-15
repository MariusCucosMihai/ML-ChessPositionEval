namespace ChessEval.Core;

public static class CsvRecordParser
{
    public static IReadOnlyList<string> ParseLine(string line)
    {
        ArgumentNullException.ThrowIfNull(line);
        var fields = new List<string>();
        var field = new System.Text.StringBuilder();
        var inQuotes = false;

        for (var index = 0; index < line.Length; index++)
        {
            var character = line[index];
            if (inQuotes)
            {
                if (character != '"')
                {
                    field.Append(character);
                    continue;
                }

                if (index + 1 < line.Length && line[index + 1] == '"')
                {
                    field.Append('"');
                    index++;
                }
                else
                {
                    inQuotes = false;
                }
            }
            else if (character == ',')
            {
                fields.Add(field.ToString());
                field.Clear();
            }
            else if (character == '"' && field.Length == 0)
            {
                inQuotes = true;
            }
            else
            {
                field.Append(character);
            }
        }

        if (inQuotes) throw new FormatException("CSV record contains an unterminated quoted field.");
        fields.Add(field.ToString());
        return fields;
    }
}
