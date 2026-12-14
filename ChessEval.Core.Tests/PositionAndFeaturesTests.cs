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

    [Fact]
    public void GeneratesLegalOpeningMovesAndAppliesPawnMove()
    {
        var position = FenParser.Parse(InitialFen);
        Assert.Equal(20, Enumerable.Range(0, 64).Sum(square => position.GetLegalMoves(square).Count));

        var next = position.ApplyMove(new ChessMove(12, 28));
        Assert.Equal(PieceColor.Black, next.SideToMove);
        Assert.Equal(new ChessPiece(PieceType.Pawn, PieceColor.White), next.GetPieceAt(28));
        Assert.Null(next.GetPieceAt(12));
        Assert.Equal(20, next.EnPassantSquare);
        Assert.Equal(0, next.HalfmoveClock);
        Assert.Equal(1, next.FullmoveNumber);
    }

    [Fact]
    public void RejectsMovesThatExposeOwnKing()
    {
        var position = FenParser.Parse("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
        Assert.DoesNotContain(new ChessMove(12, 11), position.GetLegalMoves(12));
        Assert.Contains(new ChessMove(12, 20), position.GetLegalMoves(12));
    }

    [Fact]
    public void SupportsCastlingAndUpdatesRookSquaresAndRights()
    {
        var position = FenParser.Parse("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        Assert.Contains(new ChessMove(4, 6), position.GetLegalMoves(4));
        Assert.Contains(new ChessMove(4, 2), position.GetLegalMoves(4));

        var next = position.ApplyMove(new ChessMove(4, 6));
        Assert.Equal(new ChessPiece(PieceType.King, PieceColor.White), next.GetPieceAt(6));
        Assert.Equal(new ChessPiece(PieceType.Rook, PieceColor.White), next.GetPieceAt(5));
        Assert.Null(next.GetPieceAt(7));
        Assert.Equal(CastlingRights.BlackKingSide | CastlingRights.BlackQueenSide, next.CastlingRights);
    }

    [Fact]
    public void RejectsEnPassantThatWouldExposeTheKing()
    {
        var position = FenParser.Parse("k7/8/8/4KPpr/8/8/8/8 w - g6 0 1");
        Assert.DoesNotContain(new ChessMove(37, 46), position.GetLegalMoves(37));
    }

    [Fact]
    public void AppliesEnPassantAndRemovesCapturedPawn()
    {
        var position = FenParser.Parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        var next = position.ApplyMove(new ChessMove(36, 43));

        Assert.Equal(new ChessPiece(PieceType.Pawn, PieceColor.White), next.GetPieceAt(43));
        Assert.Null(next.GetPieceAt(35));
        Assert.Null(next.EnPassantSquare);
        Assert.Equal(0, next.HalfmoveClock);
    }

    [Fact]
    public void PromotesPawnAndRejectsIllegalMoves()
    {
        var position = FenParser.Parse("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        Assert.Contains(new ChessMove(48, 56, PieceType.Queen), position.GetLegalMoves(48));
        Assert.Contains(new ChessMove(48, 56, PieceType.Knight), position.GetLegalMoves(48));
        var promoted = position.ApplyMove(new ChessMove(48, 56, PieceType.Queen));
        Assert.Equal(new ChessPiece(PieceType.Queen, PieceColor.White), promoted.GetPieceAt(56));
        Assert.Throws<ArgumentException>(() => position.ApplyMove(new ChessMove(48, 40)));
    }
}
