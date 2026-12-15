using ChessEval.Core;
using Xunit;

namespace ChessEval.Core.Tests;

public class MovePolicyTests
{
    private const string InitialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    [Fact]
    public void LearnsMovesAndOutcomeFromSanGames()
    {
        var policy = new ChessMovePolicy();
        policy.ObserveGame("1. e4 e5 2. Nf3", PieceColor.White);

        var initialRecommendation = policy.Recommend(FenParser.Parse(InitialFen)).First();
        Assert.Equal(new ChessMove(12, 28), initialRecommendation.Move);
        Assert.Equal(2d / 3d, initialRecommendation.SuccessRate);
        Assert.Equal(1, policy.GameCount);

        var afterE4 = FenParser.Parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
        var blackRecommendation = policy.Recommend(afterE4).First();
        Assert.Equal(new ChessMove(52, 36), blackRecommendation.Move);
        Assert.Equal(1d / 3d, blackRecommendation.SuccessRate);
    }

    [Fact]
    public void RanksLegalMovesOnAnUnseenPositionFromLearnedMoveTraits()
    {
        var policy = new ChessMovePolicy();
        policy.ObserveGame("1. e4 e5 2. Nf3 Nc6", PieceColor.White);
        var unseen = FenParser.Parse("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");

        var recommendations = policy.Recommend(unseen);

        Assert.NotEmpty(recommendations);
        Assert.All(recommendations, recommendation => Assert.Contains(recommendation.Move, unseen.GetLegalMoves()));
    }

    [Fact]
    public void AggregatesGameAndOpeningEvidenceButOnlyRecommendsLegalMoves()
    {
        var position = FenParser.Parse(InitialFen);
        var policy = new ChessMovePolicy();
        policy.Observe(position, new ChessMove(12, 28), 0.8, weight: 5);
        policy.Observe(position, new ChessMove(11, 27), 1);
        policy.Observe(position, new ChessMove(12, 28), 1);

        var recommendations = policy.Recommend(position);

        Assert.Equal(new ChessMove(12, 28), recommendations[0].Move);
        Assert.Equal(2, recommendations[0].Observations);
        Assert.Equal(6d, recommendations[0].SampleWeight);
        Assert.Equal(0.75d, recommendations[0].SuccessRate, 10);
        Assert.All(recommendations, recommendation =>
            Assert.Contains(recommendation.Move, position.GetLegalMoves()));
        Assert.Throws<ArgumentException>(() => policy.Observe(position, new ChessMove(12, 36), 1));
    }

    [Theory]
    [InlineData("e2e4", 12, 28, null)]
    [InlineData("a7a8n", 48, 56, PieceType.Knight)]
    [InlineData("e7e8Q", 52, 60, PieceType.Queen)]
    [InlineData("e2e9", 0, 0, null)]
    public void ParsesUciMoveIncludingPromotions(string text, int from, int to, PieceType? promotion)
    {
        var parsed = ChessMovePolicy.TryParseUciMove(text, out var move);

        Assert.Equal(text != "e2e9", parsed);
        if (parsed) Assert.Equal(new ChessMove(from, to, promotion), move);
    }

    [Fact]
    public void ParsesQuotedCsvFieldsAndEscapedQuotes()
    {
        var fields = CsvRecordParser.ParseLine("A,\"Opening, Name\",\"The \"\"Best\"\" Line\"");

        Assert.Equal(new[] { "A", "Opening, Name", "The \"Best\" Line" }, fields);
        Assert.Throws<FormatException>(() => CsvRecordParser.ParseLine("A,\"unterminated"));
    }
}
