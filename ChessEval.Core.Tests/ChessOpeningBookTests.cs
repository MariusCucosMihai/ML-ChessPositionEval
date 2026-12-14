using ChessEval.Core;
using Xunit;

namespace ChessEval.Core.Tests;

public class ChessOpeningBookTests
{
    [Fact]
    public void MatchesFenPositionIgnoringMoveCountersAndFindsNextMove()
    {
        var book = new ChessOpeningBook(
        [
            "eco\tname\tpgn",
            "C20\tKing's Pawn Game\t1. e4 e5 2. Nf3 Nc6",
            "C50\tItalian Game\t1. e4 e5 2. Nf3 Nc6 3. Bc4"
        ]);
        var afterE4 = FenParser.Parse(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 41 22");

        var result = book.Find(afterE4);

        Assert.Contains(result, opening => opening.Name == "King's Pawn Game" &&
            opening.NextMove == new ChessMove(52, 36));
        Assert.Equal(result, book.Find(FenParser.Parse(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")));
        Assert.Empty(book.Find(FenParser.Parse(
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1")));
    }

    [Fact]
    public void ResolvesCastlingAndPromotionsFromSan()
    {
        var book = new ChessOpeningBook(
        [
            "eco\tname\tpgn",
            "C60\tRuy Lopez\t1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O",
            "A00\tPromotion test\t1. a4 h5 2. a5 h4 3. a6 h3 4. axb7 hxg2 5. bxa8=Q"
        ]);

        Assert.Equal(2, book.OpeningCount);
        Assert.Equal(0, book.InvalidLineCount);
    }
}
