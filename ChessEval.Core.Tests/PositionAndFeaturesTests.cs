using ChessEval.Core;
using ChessEval.ML;
using Xunit;

namespace ChessEval.Core.Tests;

public class PositionAndFeaturesTests
{
    private const string InitialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    [Fact]
    public void ParsesInitialPositionAndPieceSquares()
    {
        var position = FenParser.Parse(InitialFen);
        Assert.Equal(PieceColor.White, position.SideToMove);
        Assert.Equal(new ChessPiece(PieceType.Rook, PieceColor.White), position.GetPieceAt(0));
        Assert.Equal(new ChessPiece(PieceType.King, PieceColor.White), position.GetPieceAt(4));
        Assert.Equal(new ChessPiece(PieceType.Pawn, PieceColor.Black), position.GetPieceAt(0, 6));
        Assert.Null(position.GetPieceAt(4, 3));
        var copy = position.GetBoardCopy();
        copy[0] = null;
        Assert.NotNull(position.GetPieceAt(0));
    }

    [Theory]
    [InlineData("w", PieceColor.White)]
    [InlineData("b", PieceColor.Black)]
    public void ParsesSideToMove(string side, PieceColor expected) => Assert.Equal(expected, FenParser.Parse($"8/8/8/8/8/8/8/8 {side} - - 0 1").SideToMove);

    [Fact]
    public void ParsesCastlingEnPassantAndMoveCounters()
    {
        var position = FenParser.Parse("8/8/8/8/8/8/8/8 b Kq e3 17 42");
        Assert.Equal(CastlingRights.WhiteKingSide | CastlingRights.BlackQueenSide, position.CastlingRights);
        Assert.Equal(20, position.EnPassantSquare);
        Assert.Equal(17, position.HalfmoveClock);
        Assert.Equal(42, position.FullmoveNumber);
        Assert.Equal(CastlingRights.None, FenParser.Parse("8/8/8/8/8/8/8/8 w - - 0 1").CastlingRights);
    }

    [Theory]
    [InlineData("")]
    [InlineData("8/8/8/8/8/8/8/9 w - - 0 1")]
    [InlineData("8/8/8/8/8/8/8/8 x - - 0 1")]
    [InlineData("8/8/8/8/8/8/8/8 w KK - 0 1")]
    [InlineData("8/8/8/8/8/8/8/8 w - z9 0 1")]
    [InlineData("8/8/8/8/8/8/8/8 w - - -1 1")]
    [InlineData("8/8/8/8/8/8/8/8 w - - 0 0")]
    [InlineData("8/8/8/8/8/8/8/8 w - - 0")]
    public void RejectsMalformedFen(string fen) => Assert.Throws<FormatException>(() => FenParser.Parse(fen));

    [Fact]
    public void ExtractsExactly782FeaturesWithExpectedEncoding()
    {
        var vector = FeatureExtractor.Extract(FenParser.Parse(InitialFen));
        Assert.Equal(782, vector.Length);
        Assert.Equal(1f, vector[(int)PieceType.Rook * 2 * 64]);
        Assert.Equal(1f, vector[768]);
        Assert.All(vector.Skip(769).Take(4), value => Assert.Equal(1f, value));
        Assert.All(vector.Skip(773).Take(8), value => Assert.Equal(0f, value));
        Assert.Equal(0f, vector[781]);
    }

    [Fact]
    public void EncodesBlackTurnEnPassantAndNormalizedHalfmove()
    {
        var vector = FeatureExtractor.Extract(FenParser.Parse("4k3/8/8/8/8/8/8/4K3 b Q e3 150 8"));
        Assert.Equal(0f, vector[768]);
        Assert.Equal(1f, vector[770]);
        Assert.Equal(1f, vector[773 + 4]);
        Assert.Equal(1f, vector[781]);
    }

    [Fact]
    public void EncodesNoEnPassantAsAllZeros()
    {
        var vector = FeatureExtractor.Extract(FenParser.Parse("8/8/8/8/8/8/8/8 w - - 50 1"));
        Assert.All(vector.Skip(773).Take(8), value => Assert.Equal(0f, value));
        Assert.Equal(0.5f, vector[781]);
    }
}
