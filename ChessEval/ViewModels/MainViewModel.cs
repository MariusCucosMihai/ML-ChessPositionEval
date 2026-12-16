using System.Collections.ObjectModel;
using System.Globalization;
using System.Net.Http.Json;
using System.Text.Json.Serialization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Platform.Storage;
using Avalonia.Platform;
using Avalonia.Input.Platform;
using Avalonia.Media;
using Avalonia.Svg;
using ChessEval.Core;
using ChessEval.ML;
using ChessEval.Training;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace ChessEval.ViewModels;

public partial class MainViewModel : ViewModelBase
{
    private const string InitialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    private const long DatasetSampleLimit = 100_000;
    private const int StockfishDepth = 12;
    private static readonly HttpClient StockfishClient = new() { Timeout = TimeSpan.FromSeconds(20) };
    private static readonly string[] OpeningAssetUris =
    [
        "avares://ChessEval/Assets/Openings/a.tsv",
        "avares://ChessEval/Assets/Openings/b.tsv",
        "avares://ChessEval/Assets/Openings/c.tsv",
        "avares://ChessEval/Assets/Openings/d.tsv",
        "avares://ChessEval/Assets/Openings/e.tsv"
    ];
    private ChessPosition _position = FenParser.Parse(InitialFen);
    private ChessOpeningBook? _openingBook;
    private ChessMovePolicy? _movePolicy;
    private PositionEvaluator? _evaluator;
    private CancellationTokenSource? _analysisCancellation;
    private CancellationTokenSource? _botMoveCancellation;
    private CancellationTokenSource? _datasetCancellation;
    private CancellationTokenSource? _stockfishCancellation;
    private PieceColor _humanColor = PieceColor.White;
    private readonly List<ChessPosition> _positions = [];
    private readonly List<ChessMove> _playedMoves = [];
    private ChessMove? _queuedPremove;
    private bool _boardFlipped;
    private bool _gameFinished;
    private int _currentPly;
    private int? _selectedFrom;
    private IReadOnlyList<ChessMove> _selectedMoves = [];

    public ObservableCollection<BoardSquareViewModel> BoardSquares { get; } = [];
    public ObservableCollection<BoardArrowViewModel> BoardArrows { get; } = [];
    public ObservableCollection<EvaluationHistoryEntry> EvaluationHistory { get; } = [];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(SelectedPageTitle))]
    [NotifyPropertyChangedFor(nameof(IsAnalysisSelected))]
    [NotifyPropertyChangedFor(nameof(IsModelSelected))]
    [NotifyPropertyChangedFor(nameof(IsTrainingSelected))]
    [NotifyPropertyChangedFor(nameof(IsDatasetSelected))]
    [NotifyPropertyChangedFor(nameof(IsSettingsSelected))]
    private string _selectedPage = "Analysis";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(SidebarColumnWidth))]
    [NotifyPropertyChangedFor(nameof(ShowNavLabels))]
    [NotifyPropertyChangedFor(nameof(SidebarToggleGlyph))]
    private bool _isSidebarCollapsed;
    private double _viewportWidth = 1440;

    [ObservableProperty] private string _currentFen = InitialFen;
    [ObservableProperty] private string _positionMessage = "Ready to analyze. Load a compatible model to see an evaluation.";
    [ObservableProperty] private string _selectedSquareMessage = "Select a square to inspect its contents.";
    [ObservableProperty] private string _sideToMove = "White to move";
    [ObservableProperty] private string _materialBalance = "—";
    [ObservableProperty] private string _evaluationText = "—";
    [ObservableProperty] private string _evaluationDetail = "No model loaded";
    [ObservableProperty] private string _bestMovesText = "Load a model to analyze candidate moves.";
    [ObservableProperty] private string _mateSearchText = "Forced-mate search is unavailable.";
    [ObservableProperty] private string _stockfishStatus = "Stockfish analysis runs automatically after a played move.";
    [ObservableProperty] private string _stockfishEvaluation = "—";
    [ObservableProperty] private string _stockfishBestMove = "—";
    [ObservableProperty] private string _stockfishContinuation = "Select Analyze to send this FEN to stockfish.online.";
    [ObservableProperty] private string _openingBookStatus = "Loading opening dataset…";
    [ObservableProperty] private string _openingName = "Loading opening dataset…";
    [ObservableProperty] private string _openingNextMoves = "";
    [ObservableProperty] private string _premoveStatus = "Premove is available while waiting for the bot.";
    [ObservableProperty] private bool _isPremoveQueued;
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(MoveEditToggleText))]
    private bool _allowMoveChanges;
    [ObservableProperty] private bool _isGameMode;
    [ObservableProperty] private bool _isBotThinking;
    [ObservableProperty] private string _gameStatus = "Choose a side to start a game.";
    [ObservableProperty] private float _evaluationBarValue = 50;
    [ObservableProperty] private string _modelStatus = "Missing";
    [ObservableProperty] private string _modelStatusDetail = "No model loaded";
    [ObservableProperty] private string _modelFileName = "—";
    [ObservableProperty] private string _modelSchemaVersion = "Not provided by model";
    [ObservableProperty] private string _modelFeatureCount = "—";
    [ObservableProperty] private string _modelChecksum = "—";
    [ObservableProperty] private string _modelDatasetFingerprint = "Not provided by model";
    [ObservableProperty] private string _datasetPath = "";
    [ObservableProperty] private string _datasetStatus = "Choose a CSV dataset to inspect.";
    [ObservableProperty] private string _datasetFingerprint = "Not available for raw CSV";
    [ObservableProperty] private string _datasetRows = "—";
    [ObservableProperty] private string _datasetCpRecords = "—";
    [ObservableProperty] private string _datasetMateRecords = "—";
    [ObservableProperty] private string _datasetInvalidRecords = "—";
    [ObservableProperty] private string _datasetPreprocessing = "Not run";
    [ObservableProperty] private string _datasetProcessedAvailability = "Not available";
    [ObservableProperty] private double _datasetProgress;
    [ObservableProperty] private bool _isInspectingDataset;
    [ObservableProperty] private string _trainingStatus = "Select a processed dataset to configure a training run.";
    [ObservableProperty] private string _trainingValidationSummary = "Validation metrics appear after training.";
    [ObservableProperty] private string _trainingRunLog = "No training run yet.";
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanStartTraining))]
    [NotifyPropertyChangedFor(nameof(TrainingButtonText))]
    private bool _isTrainingRunning;
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanStartTraining))]
    private string _trainingDatasetPath = "";
    [ObservableProperty] private string _trainingIterations = "300";
    [ObservableProperty] private string _trainingLearningRate = "0.05";
    [ObservableProperty] private string _trainingLeaves = "31";
    [ObservableProperty] private string _trainingMinimumLeaf = "100";
    [ObservableProperty] private string _trainingThreads = "4";
    [ObservableProperty] private string _trainingSampleCount = "";
    [ObservableProperty] private string _trainingFeatureSchema = "Full V4 · 857 features";

    public IReadOnlyList<string> TrainingFeatureSchemas { get; } =
    [
        "Baseline V1 · 782 features",
        "Material V2 · 799 features",
        "Pawn structure V3 · 823 features",
        "Full V4 · 857 features"
    ];

    public string SelectedPageTitle => SelectedPage switch
    {
        "Model" => "Model management",
        "Training" => "Training",
        "Dataset" => "Dataset inspector",
        "Settings" => "Settings",
        _ => "Analysis"
    };

    public bool IsAnalysisSelected => SelectedPage == "Analysis";
    public bool IsModelSelected => SelectedPage == "Model";
    public bool IsTrainingSelected => SelectedPage == "Training";
    public bool IsDatasetSelected => SelectedPage == "Dataset";
    public bool IsSettingsSelected => SelectedPage == "Settings";
    public GridLength SidebarColumnWidth => new(IsSidebarCollapsed || _viewportWidth < 1120 ? 76 : 224);
    public bool ShowNavLabels => !IsSidebarCollapsed && _viewportWidth >= 1120;
    public bool ShowSidebarToggle => _viewportWidth >= 1120;
    public string SidebarToggleGlyph => IsSidebarCollapsed ? "›" : "‹";
    public GridLength AnalysisPanelColumnWidth => new(
        _viewportWidth < 1040 ? 252 : _viewportWidth < 1220 ? 292 : 340);
    public bool CanStartTraining => !IsTrainingRunning &&
                                    !string.IsNullOrWhiteSpace(TrainingDatasetPath) &&
                                    Directory.Exists(TrainingDatasetPath);
    public string TrainingButtonText => IsTrainingRunning ? "Training…" : "Start training";
    public bool HasLoadedModel => _evaluator is not null;
    public bool CanStartGame => _evaluator is not null && !IsGameMode;
    public bool CanStopGame => IsGameMode;
    public bool CanToggleMoveEditing => !IsGameMode;
    public bool IsNotGameMode => !IsGameMode;
    public string MoveEditToggleText => AllowMoveChanges ? "Branch editing on" : "Branch editing off";
    public bool HasDatasetPath => !string.IsNullOrWhiteSpace(DatasetPath);
    public bool CanInspectDataset => HasDatasetPath && !IsInspectingDataset;
    public bool HasEvaluationHistory => EvaluationHistory.Count > 0;
    public bool ShowNoEvaluationHistory => !HasEvaluationHistory;
    public string PositionPhase => "Not available in current Core API";
    public bool CanNavigateBackward => !IsGameMode && _currentPly > 0;
    public bool CanNavigateForward => !IsGameMode && _currentPly < _playedMoves.Count;
    public string MoveHistoryStatus => _playedMoves.Count == 0
        ? "Select one of your pieces, then choose a highlighted legal destination."
        : $"Move {_currentPly} of {_playedMoves.Count}" +
          (_currentPly > 0 ? $" · {FormatMove(_playedMoves[_currentPly - 1])}" : " · Initial position");

    public MainViewModel()
    {
        _positions.Add(_position);
        UpdatePositionDetails();
        RebuildBoard();
        _ = LoadOpeningBookAsync();
    }

    public void UpdateViewportWidth(double width)
    {
        var nextWidth = Math.Max(0, width);
        if (Math.Abs(_viewportWidth - nextWidth) < 1)
            return;

        var wasCompact = _viewportWidth < 1120;
        var wasNarrow = _viewportWidth < 1040;
        var wasMedium = _viewportWidth < 1220;
        _viewportWidth = nextWidth;
        if (wasCompact != (_viewportWidth < 1120))
        {
            OnPropertyChanged(nameof(SidebarColumnWidth));
            OnPropertyChanged(nameof(ShowNavLabels));
            OnPropertyChanged(nameof(ShowSidebarToggle));
        }

        if (wasNarrow != (_viewportWidth < 1040) || wasMedium != (_viewportWidth < 1220))
            OnPropertyChanged(nameof(AnalysisPanelColumnWidth));
    }

    [RelayCommand]
    private void Navigate(string page)
    {
        if (page is "Analysis" or "Model" or "Training" or "Dataset" or "Settings")
            SelectedPage = page;
    }

    [RelayCommand]
    private void ToggleSidebar() => IsSidebarCollapsed = !IsSidebarCollapsed;

    [RelayCommand]
    private void LoadFen()
    {
        try
        {
            var parsedPosition = FenParser.Parse(CurrentFen);
            StopGameMode();
            _position = parsedPosition;
            CurrentFen = ToFen(parsedPosition);
            ResetMoveHistory(parsedPosition);
            PositionMessage = "Position loaded.";
            SelectedSquareMessage = "Select a square to inspect its contents.";
            UpdatePositionDetails();
            RebuildBoard();
            EvaluatePosition();
        }
        catch (FormatException exception)
        {
            PositionMessage = $"Invalid FEN: {exception.Message}";
        }
    }

    [RelayCommand]
    private void RestartPosition()
    {
        if (IsGameMode)
        {
            StartGame(_humanColor);
            return;
        }

        CurrentFen = InitialFen;
        LoadFen();
    }

    [RelayCommand]
    private void StartGameAsWhite() => StartGame(PieceColor.White);

    [RelayCommand]
    private void StartGameAsBlack() => StartGame(PieceColor.Black);

    [RelayCommand]
    private void StopGame() => StopGameMode();

    [RelayCommand]
    private void FirstMove() => NavigateToPly(0);

    [RelayCommand]
    private void PreviousMove() => NavigateToPly(Math.Max(0, _currentPly - 1));

    [RelayCommand]
    private void NextMove() => NavigateToPly(Math.Min(_playedMoves.Count, _currentPly + 1));

    [RelayCommand]
    private void LastMove() => NavigateToPly(_playedMoves.Count);

    [RelayCommand]
    private void ToggleMoveEditing() => AllowMoveChanges = !AllowMoveChanges;

    [RelayCommand]
    private void CancelPremove()
    {
        _queuedPremove = null;
        IsPremoveQueued = false;
        PremoveStatus = "Premove cleared.";
        RebuildBoard();
    }

    [RelayCommand]
    private void FlipBoard()
    {
        _boardFlipped = !_boardFlipped;
        RefreshBoardArrows();
        RebuildBoard();
    }

    [RelayCommand]
    private void SelectSquare(BoardSquareViewModel? square)
    {
        if (square is null) return;
        if (IsGameMode && _gameFinished)
        {
            SelectedSquareMessage = "The game is over. Restart the position to play again.";
            return;
        }

        var isPremove = IsGameMode && _position.SideToMove != _humanColor;
        if (!IsGameMode && _currentPly < _playedMoves.Count && !AllowMoveChanges)
        {
            SelectedSquareMessage = "Enable branch editing to change moves from this earlier position.";
            return;
        }

        if (_selectedFrom is not null)
        {
            var selectedMove = _selectedMoves.FirstOrDefault(move => move.To == square.Square);
            if (_selectedMoves.Any(move => move.To == square.Square))
            {
                if (isPremove)
                {
                    _queuedPremove = selectedMove.Promotion is null && IsPromotionMove(selectedMove)
                        ? selectedMove with { Promotion = PieceType.Queen }
                        : selectedMove;
                    IsPremoveQueued = true;
                    PremoveStatus = $"Premove queued · {FormatMove(_queuedPremove.Value)}";
                    SelectedSquareMessage = "Premove queued. It will only play if legal after the bot moves.";
                    _selectedFrom = null;
                    _selectedMoves = [];
                    RebuildBoard();
                    return;
                }

                if (selectedMove.Promotion is null && IsPromotionMove(selectedMove))
                    selectedMove = selectedMove with { Promotion = PieceType.Queen };
                PlayMove(selectedMove);
                return;
            }
        }

        var piece = _position.GetPieceAt(square.Square);
        var selectableColor = isPremove ? _humanColor : _position.SideToMove;
        if (piece?.Color == selectableColor)
        {
            _selectedFrom = square.Square;
            var selectionPosition = isPremove ? CreatePremovePosition() : _position;
            _selectedMoves = selectionPosition.GetLegalMoves(square.Square);
            SelectedSquareMessage = _selectedMoves.Count == 0
                ? $"{piece.Color} {piece.Type} on {square.Name} has no legal moves."
                : isPremove
                    ? $"Choose a premove destination for {piece.Type} on {square.Name}."
                    : $"{piece.Color} {piece.Type} on {square.Name} · {_selectedMoves.Count} legal destinations highlighted.";
            RebuildBoard();
            return;
        }

        _selectedFrom = null;
        _selectedMoves = [];
        SelectedSquareMessage = isPremove
            ? "Choose one of your pieces to queue a premove."
            : piece is null
                ? "Choose one of your pieces to see its legal destinations."
                : $"It is {_position.SideToMove}'s turn. Choose one of your pieces.";
        RebuildBoard();
    }

    public void MoveFromDrag(int fromSquare, int toSquare)
    {
        var from = BoardSquares.FirstOrDefault(square => square.Square == fromSquare);
        var to = BoardSquares.FirstOrDefault(square => square.Square == toSquare);
        if (from is null || to is null)
            return;

        SelectSquareCommand.Execute(from);
        SelectSquareCommand.Execute(to);
    }

    public void ToggleArrow(int fromSquare, int toSquare)
    {
        if (fromSquare == toSquare)
            return;

        var existing = BoardArrows.FirstOrDefault(arrow =>
            !arrow.IsStockfish &&
            arrow.FromSquare == fromSquare && arrow.ToSquare == toSquare);
        if (existing is not null)
        {
            BoardArrows.Remove(existing);
            return;
        }

        var isKnightMove = _position.GetPieceAt(fromSquare)?.Type == PieceType.Knight;
        BoardArrows.Add(new BoardArrowViewModel(fromSquare, toSquare, _boardFlipped, isKnightMove: isKnightMove));
    }

    [RelayCommand]
    private async Task CopyFenAsync()
    {
        var mainWindow = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.MainWindow;
        var clipboard = mainWindow?.Clipboard;
        if (clipboard is null)
        {
            PositionMessage = "Clipboard is unavailable on this platform.";
            return;
        }

        await clipboard.SetTextAsync(CurrentFen);
        PositionMessage = "FEN copied to clipboard.";
    }

    [RelayCommand]
    private async Task AnalyzeWithStockfishAsync()
    {
        await RunStockfishAnalysisAsync(CurrentFen);
    }

    private async Task RunStockfishAnalysisAsync(string fen)
    {
        CancelStockfishAnalysis();
        var cancellation = new CancellationTokenSource();
        _stockfishCancellation = cancellation;
        StockfishStatus = "Sending this FEN to stockfish.online…";
        StockfishEvaluation = "Analyzing…";
        StockfishBestMove = "Analyzing…";
        StockfishContinuation = "The public API receives the current board position.";

        try
        {
            var uri = new Uri(
                "https://stockfish.online/api/s/v2.php?fen=" +
                Uri.EscapeDataString(fen) + $"&depth={StockfishDepth}");
            var response = await StockfishClient.GetFromJsonAsync<StockfishResponse>(
                uri, cancellation.Token);
            if (!ReferenceEquals(_stockfishCancellation, cancellation))
                return;
            if (response is not { Success: true })
            {
                StockfishStatus = "Stockfish API returned an unsuccessful response.";
                StockfishEvaluation = "—";
                StockfishBestMove = "—";
                StockfishContinuation = "Try again later.";
                return;
            }

            StockfishEvaluation = response.Mate is int mate
                ? $"Mate in {mate}"
                : response.Evaluation is double evaluation && double.IsFinite(evaluation)
                    ? (evaluation >= 0 ? "+" : "") + evaluation.ToString("0.00", CultureInfo.InvariantCulture)
                    : "No score returned";
            var moveTokens = response.BestMove?.Split(' ', StringSplitOptions.RemoveEmptyEntries) ?? [];
            var bestMoveIndex = Array.IndexOf(moveTokens, "bestmove");
            StockfishBestMove = bestMoveIndex >= 0 && bestMoveIndex + 1 < moveTokens.Length
                ? moveTokens[bestMoveIndex + 1]
                : "No legal move";
            foreach (var arrow in BoardArrows.Where(arrow => arrow.IsStockfish).ToArray())
                BoardArrows.Remove(arrow);
            if (bestMoveIndex >= 0 &&
                bestMoveIndex + 1 < moveTokens.Length &&
                TryParseUciMove(moveTokens[bestMoveIndex + 1], out var fromSquare, out var toSquare) &&
                CurrentFen == fen &&
                _position.GetLegalMoves(fromSquare).Any(move => move.To == toSquare))
            {
                var isKnightMove = _position.GetPieceAt(fromSquare)?.Type == PieceType.Knight;
                BoardArrows.Add(new BoardArrowViewModel(
                    fromSquare, toSquare, _boardFlipped, isStockfish: true, isKnightMove: isKnightMove));
            }
            StockfishContinuation = string.IsNullOrWhiteSpace(response.Continuation)
                ? "No continuation returned."
                : response.Continuation;
            StockfishStatus = "Stockfish result · API evaluation is in pawns, White perspective.";
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
        {
        }
        catch (Exception exception) when (exception is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException)
        {
            if (ReferenceEquals(_stockfishCancellation, cancellation))
            {
                StockfishStatus = $"Stockfish request failed: {exception.Message}";
                StockfishEvaluation = "—";
                StockfishBestMove = "—";
                StockfishContinuation = "Check your connection or try again later.";
            }
        }
        finally
        {
            if (ReferenceEquals(_stockfishCancellation, cancellation))
                _stockfishCancellation = null;
            cancellation.Dispose();
        }
    }

    private async Task LoadOpeningBookAsync()
    {
        try
        {
            var loadedData = await Task.Run(() =>
            {
                var rows = new List<string>();
                foreach (var uri in OpeningAssetUris)
                {
                    using var stream = AssetLoader.Open(new Uri(uri));
                    using var reader = new StreamReader(stream);
                    while (reader.ReadLine() is { } line)
                        rows.Add(line);
                }

                var openingCsv = FindRawDataFile("Openings", "openings.csv");
                var invalidOpeningRows = 0;
                var importedOpenings = openingCsv is null
                    ? 0
                    : AppendKaggleOpeningRows(openingCsv, rows, out invalidOpeningRows);
                var book = new ChessOpeningBook(rows);
                var policy = new ChessMovePolicy();
                var gamesCsv = FindRawDataFile("GamesDataset", "games.csv");
                var invalidGames = 0;
                var loadedGames = gamesCsv is null ? 0 : LoadGamePolicy(gamesCsv, policy, out invalidGames);
                var tacticCsv = FindRawDataFile("tactic_evals.csv");
                var invalidTacticalRows = 0;
                var tacticalMoves = tacticCsv is null ? 0 : LoadTacticalPolicy(tacticCsv, policy, out invalidTacticalRows);
                var openingFenCsv = FindRawDataFile("Openings", "openings_fen7.csv");
                var invalidOpeningFenRows = 0;
                var openingMoves = openingFenCsv is null ? 0 : LoadOpeningFenPolicy(openingFenCsv, policy, out invalidOpeningFenRows);
                return (Book: book, Policy: policy, ImportedOpenings: importedOpenings,
                    LoadedGames: loadedGames, TacticalMoves: tacticalMoves, OpeningMoves: openingMoves,
                    InvalidRawRows: invalidOpeningRows + invalidGames +
                                    invalidTacticalRows + invalidOpeningFenRows);
            });

            _openingBook = loadedData.Book;
            _movePolicy = loadedData.Policy;
            OpeningBookStatus = $"Lichess · {loadedData.Book.OpeningCount:N0} named openings" +
                                (loadedData.ImportedOpenings == 0 ? "" : $" · {loadedData.ImportedOpenings:N0} Kaggle lines") +
                                $" · policy {loadedData.LoadedGames:N0} games / {loadedData.TacticalMoves:N0} tactical moves / " +
                                $"{loadedData.OpeningMoves:N0} opening positions" +
                                (loadedData.InvalidRawRows == 0 ? "" : $" · {loadedData.InvalidRawRows:N0} malformed rows skipped") +
                                (loadedData.Book.InvalidLineCount == 0 ? "" : $" · {loadedData.Book.InvalidLineCount:N0} invalid lines");
            UpdateOpeningDetails();
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or InvalidOperationException or UriFormatException or FormatException)
        {
            OpeningBookStatus = $"Could not load opening dataset: {exception.Message}";
            OpeningName = "Opening lookup unavailable";
            OpeningNextMoves = "";
        }
    }

    private void UpdateOpeningDetails()
    {
        if (_openingBook is null)
            return;

        var matches = _openingBook.Find(_position);
        var exactNames = matches.Where(match => match.NextMove is null).ToArray();
        OpeningName = matches.Count == 0
            ? "No named opening in this dataset."
            : exactNames.Length == 0
                ? "Opening not identified yet."
                : string.Join(Environment.NewLine, exactNames.Take(5)
                    .Select(match => $"{match.Eco} · {match.Name}"));
        var policyMoves = _movePolicy?.Recommend(_position, 3) ?? [];
        var learnedMoves = policyMoves.Select(recommendation =>
            $"{FormatMove(recommendation.Move)} ({recommendation.SuccessRate:P0}, {recommendation.Observations:N0} samples)");
        var openingMoves = matches
            .Where(match => match.NextMove is not null)
            .GroupBy(match => match.NextMove!.Value)
            .OrderByDescending(group => group.Count())
            .ThenBy(group => FormatMove(group.Key), StringComparer.Ordinal)
            .Select(group => FormatMove(group.Key))
            .Take(5);
        OpeningNextMoves = string.Join(" · ", learnedMoves.Concat(openingMoves).Distinct(StringComparer.Ordinal).Take(5));
    }

    private void CancelStockfishAnalysis()
    {
        _stockfishCancellation?.Cancel();
        _stockfishCancellation = null;
        foreach (var arrow in BoardArrows.Where(arrow => arrow.IsStockfish).ToArray())
            BoardArrows.Remove(arrow);
        StockfishStatus = "Stockfish analysis has not been requested for this position.";
        StockfishEvaluation = "—";
        StockfishBestMove = "—";
        StockfishContinuation = "Select Analyze to send this FEN to stockfish.online.";
    }

    [RelayCommand]
    private async Task LoadModelAsync()
    {
        var provider = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)
            ?.MainWindow?.StorageProvider;
        if (provider is null)
        {
            ModelStatusDetail = "File selection is unavailable on this platform.";
            return;
        }

        var files = await provider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Load ChessEval model",
            AllowMultiple = false,
            FileTypeFilter =
            [
                new FilePickerFileType("ML.NET model") { Patterns = ["*.zip", "*.mlmodel", "*.model"] },
                FilePickerFileTypes.All
            ]
        });
        if (files.Count == 0) return;
        var path = files[0].TryGetLocalPath();
        if (string.IsNullOrWhiteSpace(path))
        {
            ModelStatusDetail = "The selected model is not a local file.";
            return;
        }

        ModelStatusDetail = "Loading and checking the model feature input…";
        PositionEvaluator? loaded = null;
        try
        {
            loaded = await Task.Run(() => PositionEvaluator.Load(path));
            var previous = _evaluator;
            CancelPositionAnalysis();
            CancelBotMove();
            _evaluator = loaded;
            loaded = null;
            previous?.Dispose();

            ModelStatus = "Loaded";
            ModelStatusDetail = $"Compatible with schema v{(int)_evaluator.SchemaVersion} ({_evaluator.FeatureCount} features).";
            ModelFileName = _evaluator.ModelFileName;
            ModelSchemaVersion = $"v{(int)_evaluator.SchemaVersion}";
            ModelFeatureCount = _evaluator.FeatureCount.ToString(CultureInfo.InvariantCulture);
            ModelChecksum = _evaluator.Checksum;
            ModelDatasetFingerprint = "Not embedded by current model format";
            OnPropertyChanged(nameof(HasLoadedModel));
            OnPropertyChanged(nameof(CanStartGame));
            EvaluatePosition();
            UpdateGameStatus();
            if (IsGameMode && !_gameFinished && _position.SideToMove != _humanColor)
                ScheduleBotMove();
        }
        catch (Exception exception) when (exception is not OutOfMemoryException and not StackOverflowException)
        {
            loaded?.Dispose();
            ModelStatus = _evaluator is null ? "Incompatible" : "Loaded";
            ModelStatusDetail = _evaluator is null
                ? exception.Message
                : $"Could not load the selected model; the previous model remains active. {exception.Message}";
            ModelFileName = _evaluator?.ModelFileName ?? System.IO.Path.GetFileName(path);
            OnPropertyChanged(nameof(HasLoadedModel));
        }
    }

    [RelayCommand]
    private async Task ChooseDatasetAsync()
    {
        var provider = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)
            ?.MainWindow?.StorageProvider;
        if (provider is null)
        {
            DatasetStatus = "File selection is unavailable on this platform.";
            return;
        }

        var files = await provider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Select a FEN,Evaluation CSV",
            AllowMultiple = false,
            FileTypeFilter =
            [
                new FilePickerFileType("CSV dataset") { Patterns = ["*.csv"] },
                FilePickerFileTypes.All
            ]
        });
        if (files.Count == 0) return;
        var path = files[0].TryGetLocalPath();
        if (string.IsNullOrWhiteSpace(path))
        {
            DatasetStatus = "The selected dataset is not a local file.";
            return;
        }

        DatasetPath = path;
        DatasetStatus = "Dataset selected. Run a streaming sample inspection.";
        OnPropertyChanged(nameof(HasDatasetPath));
        OnPropertyChanged(nameof(CanInspectDataset));
    }

    [RelayCommand]
    private async Task ChooseTrainingDatasetDirectoryAsync()
    {
        var provider = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)
            ?.MainWindow?.StorageProvider;
        if (provider is null)
        {
            TrainingStatus = "Folder selection is unavailable on this platform.";
            return;
        }

        var folders = await provider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Select a processed dataset directory",
            AllowMultiple = false
        });
        if (folders.Count > 0)
            TrainingDatasetPath = folders[0].TryGetLocalPath() ?? folders[0].Name;
    }

    [RelayCommand]
    private async Task InspectDatasetAsync()
    {
        if (!HasDatasetPath) return;
        _datasetCancellation?.Dispose();
        _datasetCancellation = new CancellationTokenSource();
        IsInspectingDataset = true;
        OnPropertyChanged(nameof(CanInspectDataset));
        DatasetProgress = 0;
        DatasetStatus = $"Inspecting up to {DatasetSampleLimit:N0} rows…";
        var cancellationToken = _datasetCancellation.Token;
        IProgress<DatasetProgress> progress = new Progress<DatasetProgress>(value =>
        {
            DatasetProgress = Math.Min(100, value.Rows * 100d / DatasetSampleLimit);
            DatasetStatus = $"Scanned {value.Rows:N0} rows…";
        });

        try
        {
            var report = await Task.Run(() => DatasetInspector.Inspect(
                DatasetPath, DatasetSampleLimit, progress: value => progress.Report(value),
                cancellationToken: cancellationToken, duplicateFilterPower: 20), cancellationToken);

            DatasetRows = report.RowsRead.ToString("N0", CultureInfo.InvariantCulture);
            DatasetCpRecords = report.Centipawns.NumericCount.ToString("N0", CultureInfo.InvariantCulture);
            DatasetMateRecords = report.MateCount.ToString("N0", CultureInfo.InvariantCulture);
            DatasetInvalidRecords = report.InvalidRows.ToString("N0", CultureInfo.InvariantCulture);
            DatasetPreprocessing = "Not run";
            DatasetProcessedAvailability = "Not connected to a preprocessing API";
            DatasetStatus = $"Inspection complete · {report.ValidFens:N0} structurally valid FENs · {report.InvalidFens:N0} malformed FENs";
            DatasetProgress = 100;
        }
        catch (OperationCanceledException)
        {
            DatasetStatus = "Dataset inspection cancelled.";
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or FormatException or ArgumentException)
        {
            DatasetStatus = $"Dataset inspection failed: {exception.Message}";
        }
        finally
        {
            IsInspectingDataset = false;
            OnPropertyChanged(nameof(CanInspectDataset));
            _datasetCancellation?.Dispose();
            _datasetCancellation = null;
        }
    }

    [RelayCommand]
    private void CancelDatasetInspection() => _datasetCancellation?.Cancel();

    [RelayCommand]
    private async Task StartTrainingAsync()
    {
        if (!CanStartTraining)
        {
            TrainingStatus = "Choose a processed dataset before starting training.";
            return;
        }

        try
        {
            var manifest = DatasetPreprocessor.LoadManifest(TrainingDatasetPath);
            var configuration = new TrainingConfiguration
            {
                ExperimentName = "desktop",
                Seed = manifest.Seed,
                NumberOfIterations = ParseTrainingInteger(TrainingIterations, "iterations"),
                LearningRate = ParseTrainingDouble(TrainingLearningRate, "learning rate"),
                NumberOfLeaves = ParseTrainingInteger(TrainingLeaves, "number of leaves"),
                MinimumExampleCountPerLeaf = ParseTrainingInteger(TrainingMinimumLeaf, "minimum samples per leaf"),
                NumberOfThreads = ParseTrainingInteger(TrainingThreads, "thread count"),
                FeatureSchemaVersion = TrainingFeatureSchema switch
                {
                    "Baseline V1 · 782 features" => FeatureSchemaVersion.BaselineV1,
                    "Material V2 · 799 features" => FeatureSchemaVersion.MaterialV2,
                    "Pawn structure V3 · 823 features" => FeatureSchemaVersion.PawnStructureV3,
                    "Full V4 · 857 features" => FeatureSchemaVersion.FullV4,
                    _ => throw new ArgumentException("Choose a supported feature schema.")
                }
            };
            configuration.Validate();
            long? sampleCount = string.IsNullOrWhiteSpace(TrainingSampleCount)
                ? null
                : long.TryParse(TrainingSampleCount, NumberStyles.None, CultureInfo.InvariantCulture, out var parsedSampleCount)
                    ? parsedSampleCount
                    : throw new FormatException("Training sample size must be a positive whole number.");
            if (sampleCount is <= 0)
                throw new ArgumentOutOfRangeException(nameof(TrainingSampleCount), "Training sample size must be positive.");

            IsTrainingRunning = true;
            OnPropertyChanged(nameof(CanStartTraining));
            TrainingStatus = "Training is running in the background. The held-out test partition is not used.";
            TrainingRunLog = $"Dataset: {manifest.DatasetFingerprint}{Environment.NewLine}" +
                             $"Schema: {configuration.FeatureSchemaVersion}{Environment.NewLine}" +
                             $"Seed: {manifest.Seed}{Environment.NewLine}Training in progress…";

            var result = await Task.Run(() => ModelTrainer.Train(
                TrainingDatasetPath, configuration, requestedTrainingRecords: sampleCount));
            var metrics = result.Report.ValidationMetrics;
            TrainingValidationSummary =
                $"Validation · MAE {metrics.MeanAbsoluteError:N2} CP · RMSE {metrics.RootMeanSquaredError:N2} CP · " +
                $"R² {metrics.RSquared:N4} · {metrics.Count:N0} records";
            TrainingStatus = $"Training complete · {result.Report.TrainingRecords:N0} training records, " +
                             $"{result.Report.ValidationRecords:N0} validation records.";
            TrainingRunLog = $"Model: {result.ModelPath}{Environment.NewLine}" +
                             $"Experiment report: {result.ExperimentReportPath}{Environment.NewLine}" +
                             $"Training time: {TimeSpan.FromMilliseconds(result.Report.TrainingDurationMilliseconds)}";
        }
        catch (Exception exception) when (exception is not OutOfMemoryException and not StackOverflowException)
        {
            TrainingStatus = $"Training failed: {exception.Message}";
            TrainingRunLog = exception.ToString();
        }
        finally
        {
            IsTrainingRunning = false;
            OnPropertyChanged(nameof(CanStartTraining));
        }
    }

    private static int ParseTrainingInteger(string value, string label) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var parsed)
            ? parsed
            : throw new FormatException($"{label} must be a positive whole number.");

    private static double ParseTrainingDouble(string value, string label) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed) &&
        double.IsFinite(parsed)
            ? parsed
            : throw new FormatException($"{label} must be a valid number.");

    private void EvaluatePosition()
    {
        CancelPositionAnalysis();
        CancelStockfishAnalysis();
        UpdateOpeningDetails();
        if (_evaluator is null)
        {
            EvaluationText = "—";
            EvaluationDetail = "No model loaded";
            EvaluationBarValue = 50;
            BestMovesText = FormatPolicyRecommendations(_position) ??
                            "Load a model to analyze candidate moves.";
            MateSearchText = "Load a model to start analysis.";
            return;
        }

        if (_position.GetLegalMoves().Count == 0)
        {
            EvaluationText = "—";
            EvaluationDetail = _position.IsInCheck() ? "Checkmate" : "Stalemate";
            BestMovesText = "No legal moves.";
            MateSearchText = EvaluationDetail;
            EvaluationBarValue = 50;
            return;
        }

        try
        {
            var centipawns = _evaluator.PredictCentipawns(_position);
            EvaluationText = (centipawns >= 0 ? "+" : "") +
                             (centipawns / 100f).ToString("0.00", CultureInfo.InvariantCulture);
            EvaluationDetail = $"{centipawns.ToString("+0.##;-0.##;0", CultureInfo.InvariantCulture)} CP · White perspective";
            EvaluationBarValue = 50 + Math.Clamp(centipawns, -1000, 1000) / 20f;
            EvaluationHistory.Insert(0, new EvaluationHistoryEntry(
                CurrentFen, EvaluationText, DateTime.Now.ToString("HH:mm:ss", CultureInfo.InvariantCulture)));
            while (EvaluationHistory.Count > 12) EvaluationHistory.RemoveAt(EvaluationHistory.Count - 1);
            OnPropertyChanged(nameof(HasEvaluationHistory));
            OnPropertyChanged(nameof(ShowNoEvaluationHistory));
            PositionMessage = "Position evaluated by the loaded model.";
            StartPositionAnalysis(_evaluator, _position);
        }
        catch (Exception exception) when (exception is InvalidDataException or InvalidOperationException or ArgumentException)
        {
            EvaluationText = "—";
            EvaluationDetail = "Prediction failed";
            PositionMessage = $"Evaluation failed: {exception.Message}";
        }

    }

    private void StartGame(PieceColor humanColor)
    {
        if (_evaluator is null)
        {
            GameStatus = "Load a compatible model before starting a game.";
            return;
        }

        CancelBotMove();
        _humanColor = humanColor;
        _gameFinished = false;
        _boardFlipped = humanColor == PieceColor.Black;
        IsGameMode = true;
        OnPropertyChanged(nameof(CanStartGame));
        OnPropertyChanged(nameof(CanStopGame));
        OnPropertyChanged(nameof(CanToggleMoveEditing));
        OnPropertyChanged(nameof(IsNotGameMode));
        AllowMoveChanges = false;
        CurrentFen = InitialFen;
        _position = FenParser.Parse(InitialFen);
        ResetMoveHistory(_position);
        SelectedSquareMessage = "Select one of your pieces to make a move.";
        PositionMessage = $"Game started · you play {_humanColor}.";
        UpdatePositionDetails();
        RebuildBoard();
        EvaluatePosition();
        UpdateGameStatus();
        if (_position.SideToMove != _humanColor)
            ScheduleBotMove();
    }

    private void StopGameMode()
    {
        if (!IsGameMode && _botMoveCancellation is null) return;
        CancelBotMove();
        _queuedPremove = null;
        IsPremoveQueued = false;
        PremoveStatus = "Premove is available while waiting for the bot.";
        _gameFinished = false;
        IsGameMode = false;
        GameStatus = "Game stopped.";
        OnPropertyChanged(nameof(CanStartGame));
        OnPropertyChanged(nameof(CanStopGame));
        OnPropertyChanged(nameof(CanToggleMoveEditing));
        OnPropertyChanged(nameof(IsNotGameMode));
        UpdateMoveNavigationState();
        RebuildBoard();
    }

    private void UpdateGameStatus()
    {
        if (!IsGameMode) return;
        var legalMoves = _position.GetLegalMoves();
        _gameFinished = false;
        if (legalMoves.Count == 0)
        {
            _gameFinished = true;
            GameStatus = _position.IsInCheck()
                ? $"Checkmate · {(_position.SideToMove == _humanColor ? "bot wins" : "you win")}."
                : "Draw by stalemate.";
            CancelBotMove();
            return;
        }

        if (_position.HalfmoveClock >= 100)
        {
            _gameFinished = true;
            GameStatus = "Draw by the 50-move rule.";
            CancelBotMove();
            return;
        }

        var currentKey = GetRepetitionKey(_position);
        var repetitions = _positions.Count(position => GetRepetitionKey(position) == currentKey);
        if (repetitions >= 3)
        {
            _gameFinished = true;
            GameStatus = "Draw by threefold repetition.";
            CancelBotMove();
            return;
        }

        GameStatus = IsBotThinking
            ? "Bot is thinking…"
            : _position.SideToMove == _humanColor
                ? $"Your turn · {_humanColor}."
                : "Bot to move.";
    }

    private static string GetRepetitionKey(ChessPosition position)
    {
        var fields = ToFen(position).Split(' ', StringSplitOptions.RemoveEmptyEntries);
        return string.Join(' ', fields.Take(4));
    }

    private void ScheduleBotMove()
    {
        if (!IsGameMode || _gameFinished || _evaluator is null || _position.SideToMove == _humanColor)
            return;

        CancelBotMove();
        var cancellation = new CancellationTokenSource();
        _botMoveCancellation = cancellation;
        var evaluator = _evaluator;
        var position = _position;
        IsBotThinking = true;
        GameStatus = "Bot is thinking…";
        SelectedSquareMessage = "The bot is choosing its best move…";
        RebuildBoard();
        _ = PlayBotMoveAsync(evaluator, position, cancellation);
    }

    private async Task PlayBotMoveAsync(
        PositionEvaluator evaluator, ChessPosition position, CancellationTokenSource cancellation)
    {
        try
        {
            var candidate = await Task.Run(
                () => _movePolicy?.Recommend(position, 1).FirstOrDefault() is { } recommendation
                    ? new MoveCandidate(recommendation.Move, 0)
                    : evaluator.GetBestMove(position, cancellation.Token), cancellation.Token);
            if (!ReferenceEquals(_botMoveCancellation, cancellation) ||
                !ReferenceEquals(_evaluator, evaluator) || !ReferenceEquals(_position, position) ||
                !IsGameMode)
                return;

            _botMoveCancellation = null;
            IsBotThinking = false;
            if (candidate is null)
            {
                UpdateGameStatus();
                return;
            }

            PlayMove(candidate.Move);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception exception) when (exception is InvalidDataException or InvalidOperationException or ArgumentException)
        {
            if (ReferenceEquals(_botMoveCancellation, cancellation))
            {
                _botMoveCancellation = null;
                IsBotThinking = false;
                GameStatus = $"Bot move failed: {exception.Message}";
            }
        }
        finally
        {
            if (ReferenceEquals(_botMoveCancellation, cancellation))
            {
                _botMoveCancellation = null;
                IsBotThinking = false;
            }
            cancellation.Dispose();
        }
    }

    private void CancelBotMove()
    {
        _botMoveCancellation?.Cancel();
        _botMoveCancellation = null;
        IsBotThinking = false;
    }

    private void StartPositionAnalysis(PositionEvaluator evaluator, ChessPosition position)
    {
        var cancellation = new CancellationTokenSource();
        _analysisCancellation = cancellation;
        BestMovesText = "Analyzing candidate moves…";
        MateSearchText = "Searching for forced mate in up to 3 moves…";
        _ = AnalyzePositionAsync(evaluator, position, cancellation);
    }

    private async Task AnalyzePositionAsync(
        PositionEvaluator evaluator, ChessPosition position, CancellationTokenSource cancellation)
    {
        try
        {
            var analysis = await Task.Run(
                () => evaluator.AnalyzePosition(position, cancellation.Token), cancellation.Token);
            if (!ReferenceEquals(_analysisCancellation, cancellation) ||
                !ReferenceEquals(_evaluator, evaluator) || !ReferenceEquals(_position, position))
                return;

            BestMovesText = analysis.BestMoves.Count == 0
                ? "No legal moves."
                : string.Join(Environment.NewLine, analysis.BestMoves.Select((candidate, index) =>
                    $"{index + 1}. {FormatMove(candidate.Move)}  {FormatEvaluation(candidate.ScoreCentipawns)}"));
            var policyRecommendations = FormatPolicyRecommendations(position);
            if (policyRecommendations is not null)
                BestMovesText += Environment.NewLine + "Game policy:" + Environment.NewLine + policyRecommendations;

            var mateSearch = analysis.MateSearch;
            MateSearchText = mateSearch.ForcedMate is { } mate
                ? $"Forced mate in {mate.MovesToMate} · {FormatMove(mate.FirstMove)}"
                : mateSearch.SearchCompleted
                    ? "No forced mate found within 3 moves."
                    : "Mate search limit reached; no conclusion.";
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception exception) when (exception is InvalidDataException or InvalidOperationException or ArgumentException)
        {
            if (ReferenceEquals(_analysisCancellation, cancellation))
            {
                BestMovesText = "Candidate move analysis failed.";
                MateSearchText = $"Mate search failed: {exception.Message}";
            }
        }
        finally
        {
            if (ReferenceEquals(_analysisCancellation, cancellation))
                _analysisCancellation = null;
            cancellation.Dispose();
        }
    }

    private void CancelPositionAnalysis()
    {
        _analysisCancellation?.Cancel();
        _analysisCancellation = null;
    }

    private static string FormatEvaluation(float centipawns) =>
        (centipawns >= 0 ? "+" : "") +
        (centipawns / 100f).ToString("0.00", CultureInfo.InvariantCulture);

    private void UpdatePositionDetails()
    {
        SideToMove = _position.SideToMove == PieceColor.White ? "White to move" : "Black to move";
        var whiteMaterial = 0;
        var blackMaterial = 0;
        for (var square = 0; square < 64; square++)
        {
            var piece = _position.GetPieceAt(square);
            if (piece is null) continue;
            var value = piece.Type switch
            {
                PieceType.Pawn => 100,
                PieceType.Knight => 320,
                PieceType.Bishop => 330,
                PieceType.Rook => 500,
                PieceType.Queen => 900,
                _ => 0
            };
            if (piece.Color == PieceColor.White) whiteMaterial += value;
            else blackMaterial += value;
        }

        var difference = (whiteMaterial - blackMaterial) / 100f;
        MaterialBalance = $"White {(difference >= 0 ? "+" : "")}{difference:0.00}";
    }

    private ChessPosition CreatePremovePosition()
    {
        var fields = ToFen(_position).Split(' ');
        fields[1] = _humanColor == PieceColor.White ? "w" : "b";
        fields[3] = "-";
        return FenParser.Parse(string.Join(' ', fields));
    }

    private bool IsPromotionMove(ChessMove move)
    {
        var piece = _position.GetPieceAt(move.From);
        return piece?.Type == PieceType.Pawn &&
               move.To / 8 == (piece.Color == PieceColor.White ? 7 : 0);
    }

    private void RefreshBoardArrows()
    {
        var arrows = BoardArrows
            .Select(arrow => (arrow.FromSquare, arrow.ToSquare, arrow.IsStockfish, arrow.IsKnightMove))
            .ToArray();
        BoardArrows.Clear();
        foreach (var (from, to, isStockfish, isKnightMove) in arrows)
            BoardArrows.Add(new BoardArrowViewModel(from, to, _boardFlipped, isStockfish, isKnightMove));
    }

    private string? FormatPolicyRecommendations(ChessPosition position)
    {
        var recommendations = _movePolicy?.Recommend(position, 3);
        if (recommendations is null or { Count: 0 }) return null;
        return string.Join(Environment.NewLine, recommendations.Select((recommendation, index) =>
            $"{index + 1}. {FormatMove(recommendation.Move)}  {recommendation.SuccessRate:P0} " +
            $"({recommendation.Observations:N0} samples)"));
    }

    private static string? FindRawDataFile(params string[] pathParts)
    {
        var roots = new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory };
        foreach (var root in roots)
        {
            for (var directory = new DirectoryInfo(root); directory is not null; directory = directory.Parent)
            {
                var candidate = Path.Combine(directory.FullName, "data", "raw", Path.Combine(pathParts));
                if (File.Exists(candidate)) return candidate;
            }
        }

        return null;
    }

    private static int AppendKaggleOpeningRows(string path, ICollection<string> openingRows, out int invalidRows)
    {
        invalidRows = 0;
        using var reader = File.OpenText(path);
        var header = CsvRecordParser.ParseLine(reader.ReadLine() ?? "");
        var openingIndex = FindColumn(header, "Opening");
        var ecoIndex = FindColumn(header, "ECO");
        var movesIndex = FindColumn(header, "Moves");
        if (openingIndex < 0 || ecoIndex < 0 || movesIndex < 0)
            throw new FormatException("Kaggle openings CSV must contain Opening, ECO, and Moves columns.");

        var imported = 0;
        while (reader.ReadLine() is { } line)
        {
            try
            {
                var fields = CsvRecordParser.ParseLine(line);
                var maximumIndex = Math.Max(openingIndex, Math.Max(ecoIndex, movesIndex));
                if (fields.Count <= maximumIndex ||
                    string.IsNullOrWhiteSpace(fields[openingIndex]) ||
                    string.IsNullOrWhiteSpace(fields[ecoIndex]) ||
                    string.IsNullOrWhiteSpace(fields[movesIndex]))
                {
                    invalidRows++;
                    continue;
                }

                openingRows.Add($"{fields[ecoIndex].Trim()}\t{fields[openingIndex].Trim()}\t{fields[movesIndex].Trim()}");
                imported++;
            }
            catch (FormatException)
            {
                invalidRows++;
            }
        }

        return imported;
    }

    private static int LoadGamePolicy(string path, ChessMovePolicy policy, out int invalidGames)
    {
        invalidGames = 0;
        using var reader = File.OpenText(path);
        var header = CsvRecordParser.ParseLine(reader.ReadLine() ?? "");
        var movesIndex = FindColumn(header, "moves");
        var winnerIndex = FindColumn(header, "winner");
        if (movesIndex < 0 || winnerIndex < 0)
            throw new FormatException("Games CSV must contain moves and winner columns.");

        while (reader.ReadLine() is { } line)
        {
            try
            {
                var fields = CsvRecordParser.ParseLine(line);
                if (fields.Count <= Math.Max(movesIndex, winnerIndex)) { invalidGames++; continue; }
                var winner = fields[winnerIndex].Trim().ToLowerInvariant() switch
                {
                    "white" => PieceColor.White,
                    "black" => PieceColor.Black,
                    "draw" => (PieceColor?)null,
                    _ => null
                };
                var knownResult = fields[winnerIndex].Trim().Equals("white", StringComparison.OrdinalIgnoreCase) ||
                                  fields[winnerIndex].Trim().Equals("black", StringComparison.OrdinalIgnoreCase) ||
                                  fields[winnerIndex].Trim().Equals("draw", StringComparison.OrdinalIgnoreCase);
                if (!knownResult) continue;
                policy.ObserveGame(fields[movesIndex], winner);
            }
            catch (Exception exception) when (exception is FormatException or ArgumentException or InvalidOperationException)
            {
                invalidGames++;
            }
        }

        return policy.GameCount;
    }

    private static int LoadOpeningFenPolicy(string path, ChessMovePolicy policy, out int invalidRows)
    {
        invalidRows = 0;
        using var reader = File.OpenText(path);
        var header = CsvRecordParser.ParseLine(reader.ReadLine() ?? "");
        var fenIndex = FindColumn(header, "fen");
        var moveIndex = FindColumn(header, "best_move");
        var winRateIndex = FindColumn(header, "winning_percentage");
        if (fenIndex < 0 || moveIndex < 0 || winRateIndex < 0)
            throw new FormatException("Opening FEN CSV must contain fen, best_move, and winning_percentage columns.");

        var imported = 0;
        while (reader.ReadLine() is { } line)
        {
            try
            {
                var fields = CsvRecordParser.ParseLine(line);
                var maximumIndex = Math.Max(fenIndex, Math.Max(moveIndex, winRateIndex));
                if (fields.Count <= maximumIndex ||
                    !ChessMovePolicy.TryParseUciMove(fields[moveIndex], out var move) ||
                    !double.TryParse(fields[winRateIndex], NumberStyles.Float, CultureInfo.InvariantCulture, out var winRate) ||
                    !double.IsFinite(winRate) || winRate is < 0 or > 100)
                {
                    invalidRows++;
                    continue;
                }

                policy.Observe(FenParser.Parse(fields[fenIndex]), move, winRate / 100d);
                imported++;
            }
            catch (Exception exception) when (exception is FormatException or ArgumentException or InvalidOperationException)
            {
                invalidRows++;
            }
        }

        return imported;
    }

    private static int LoadTacticalPolicy(string path, ChessMovePolicy policy, out int invalidRows)
    {
        invalidRows = 0;
        using var reader = File.OpenText(path);
        var header = CsvRecordParser.ParseLine(reader.ReadLine() ?? "");
        var fenIndex = FindColumn(header, "FEN");
        var moveIndex = FindColumn(header, "Move");
        var evaluationIndex = FindColumn(header, "Evaluation");
        if (fenIndex < 0 || moveIndex < 0 || evaluationIndex < 0)
            throw new FormatException("Tactical evaluation CSV must contain FEN, Evaluation, and Move columns.");

        var imported = 0;
        while (reader.ReadLine() is { } line)
        {
            try
            {
                var fields = CsvRecordParser.ParseLine(line);
                var maximumIndex = Math.Max(fenIndex, Math.Max(moveIndex, evaluationIndex));
                if (fields.Count <= maximumIndex ||
                    !EvaluationParser.TryParse(fields[evaluationIndex], out _) ||
                    !ChessMovePolicy.TryParseUciMove(fields[moveIndex], out var move))
                {
                    invalidRows++;
                    continue;
                }

                policy.Observe(FenParser.Parse(fields[fenIndex]), move, successRate: 1d, weight: 2d);
                imported++;
            }
            catch (Exception exception) when (exception is FormatException or ArgumentException or InvalidOperationException)
            {
                invalidRows++;
            }
        }

        return imported;
    }

    private static int FindColumn(IReadOnlyList<string> header, string name)
    {
        for (var index = 0; index < header.Count; index++)
            if (string.Equals(header[index].Trim(), name, StringComparison.OrdinalIgnoreCase))
                return index;
        return -1;
    }

    private static bool TryParseUciMove(string move, out int fromSquare, out int toSquare)
    {
        fromSquare = 0;
        toSquare = 0;
        if (move.Length is not (4 or 5) ||
            move[0] is < 'a' or > 'h' ||
            move[1] is < '1' or > '8' ||
            move[2] is < 'a' or > 'h' ||
            move[3] is < '1' or > '8' ||
            (move.Length == 5 && move[4] is not ('n' or 'b' or 'r' or 'q')))
            return false;

        fromSquare = (move[1] - '1') * 8 + move[0] - 'a';
        toSquare = (move[3] - '1') * 8 + move[2] - 'a';
        return true;
    }

    private void RebuildBoard()
    {
        BoardSquares.Clear();
        for (var displayRank = 0; displayRank < 8; displayRank++)
        {
            for (var displayFile = 0; displayFile < 8; displayFile++)
            {
                var file = _boardFlipped ? 7 - displayFile : displayFile;
                var rank = _boardFlipped ? displayRank : 7 - displayRank;
                var square = rank * 8 + file;
                BoardSquares.Add(new BoardSquareViewModel(
                    square,
                    $"{(char)('a' + file)}{rank + 1}",
                    _position.GetPieceAt(square),
                    (file + rank) % 2 == 0,
                    displayRank == 7 ? ((char)('a' + file)).ToString() : "",
                    displayFile == 0 ? (rank + 1).ToString(CultureInfo.InvariantCulture) : "",
                    SelectSquareCommand,
                    _selectedFrom == square,
                    _selectedMoves.Any(move => move.To == square),
                    IsLastMoveSquare(square),
                    _queuedPremove is { } premove && (premove.From == square || premove.To == square)));
            }
        }
    }

    private void PlayMove(ChessMove move)
    {
        try
        {
            if (_currentPly < _playedMoves.Count)
            {
                _playedMoves.RemoveRange(_currentPly, _playedMoves.Count - _currentPly);
                _positions.RemoveRange(_currentPly + 1, _positions.Count - _currentPly - 1);
            }

            _position = _position.ApplyMove(move);
            _playedMoves.Add(move);
            _positions.Add(_position);
            _currentPly++;
            _selectedFrom = null;
            _selectedMoves = [];
            CurrentFen = ToFen(_position);
            BoardArrows.Clear();
            var movesAvailable = Enumerable.Range(0, 64)
                .Any(from => _position.GetLegalMoves(from).Count > 0);
            SelectedSquareMessage = movesAvailable
                ? $"{_position.SideToMove} to move."
                : "No legal moves remain in this position.";
            PositionMessage = $"Played {FormatMove(move)}.";
            UpdatePositionDetails();
            RebuildBoard();
            UpdateMoveNavigationState();
            EvaluatePosition();
            _ = RunStockfishAnalysisAsync(CurrentFen);
            if (IsGameMode)
            {
                UpdateGameStatus();
                if (_gameFinished)
                {
                    _queuedPremove = null;
                    IsPremoveQueued = false;
                    return;
                }

                if (_position.SideToMove == _humanColor && _queuedPremove is ChessMove premove)
                {
                    _queuedPremove = null;
                    IsPremoveQueued = false;
                    if (_position.GetLegalMoves(premove.From).Contains(premove))
                    {
                        PremoveStatus = "Premove played.";
                        PlayMove(premove);
                        return;
                    }

                    PremoveStatus = "Premove cancelled because it is no longer legal.";
                    SelectedSquareMessage = PremoveStatus;
                    RebuildBoard();
                }

                if (!_gameFinished && _position.SideToMove != _humanColor)
                    ScheduleBotMove();
            }
        }
        catch (ArgumentException exception)
        {
            SelectedSquareMessage = $"Move could not be played: {exception.Message}";
        }
    }

    private void NavigateToPly(int ply)
    {
        if (IsGameMode || ply < 0 || ply > _playedMoves.Count) return;
        _currentPly = ply;
        _position = _positions[ply];
        _selectedFrom = null;
        _selectedMoves = [];
        BoardArrows.Clear();
        CurrentFen = ToFen(_position);
        SelectedSquareMessage = "Position restored from move history.";
        PositionMessage = ply == 0 ? "Showing the initial position." : $"Showing move {ply}.";
        UpdatePositionDetails();
        RebuildBoard();
        UpdateMoveNavigationState();
        EvaluatePosition();
        _ = RunStockfishAnalysisAsync(CurrentFen);
    }

    private void ResetMoveHistory(ChessPosition position)
    {
        _positions.Clear();
        _positions.Add(position);
        _playedMoves.Clear();
        _currentPly = 0;
        _selectedFrom = null;
        _selectedMoves = [];
        _queuedPremove = null;
        IsPremoveQueued = false;
        BoardArrows.Clear();
        UpdateMoveNavigationState();
    }

    private void UpdateMoveNavigationState()
    {
        OnPropertyChanged(nameof(CanNavigateBackward));
        OnPropertyChanged(nameof(CanNavigateForward));
        OnPropertyChanged(nameof(MoveHistoryStatus));
    }

    private bool IsLastMoveSquare(int square)
    {
        if (_currentPly == 0) return false;
        var move = _playedMoves[_currentPly - 1];
        return square == move.From || square == move.To;
    }

    private static string FormatMove(ChessMove move) =>
        $"{SquareName(move.From)}{SquareName(move.To)}" +
        (move.Promotion is PieceType promotion ? $"={promotion}" : "");

    private static string SquareName(int square) =>
        $"{(char)('a' + square % 8)}{square / 8 + 1}";

    private static string ToFen(ChessPosition position)
    {
        var board = new System.Text.StringBuilder();
        for (var rank = 7; rank >= 0; rank--)
        {
            if (rank != 7) board.Append('/');
            var emptySquares = 0;
            for (var file = 0; file < 8; file++)
            {
                var piece = position.GetPieceAt(file, rank);
                if (piece is null)
                {
                    emptySquares++;
                    continue;
                }

                if (emptySquares > 0)
                {
                    board.Append(emptySquares);
                    emptySquares = 0;
                }

                var symbol = piece.Type switch
                {
                    PieceType.Pawn => 'p',
                    PieceType.Knight => 'n',
                    PieceType.Bishop => 'b',
                    PieceType.Rook => 'r',
                    PieceType.Queen => 'q',
                    _ => 'k'
                };
                board.Append(piece.Color == PieceColor.White ? char.ToUpperInvariant(symbol) : symbol);
            }

            if (emptySquares > 0) board.Append(emptySquares);
        }

        var castling = new System.Text.StringBuilder();
        if (position.CastlingRights.HasFlag(CastlingRights.WhiteKingSide)) castling.Append('K');
        if (position.CastlingRights.HasFlag(CastlingRights.WhiteQueenSide)) castling.Append('Q');
        if (position.CastlingRights.HasFlag(CastlingRights.BlackKingSide)) castling.Append('k');
        if (position.CastlingRights.HasFlag(CastlingRights.BlackQueenSide)) castling.Append('q');
        var enPassant = position.EnPassantSquare is int target
            ? $"{(char)('a' + target % 8)}{target / 8 + 1}"
            : "-";
        return $"{board} {(position.SideToMove == PieceColor.White ? "w" : "b")} " +
               $"{(castling.Length == 0 ? "-" : castling)} {enPassant} {position.HalfmoveClock} {position.FullmoveNumber}";
    }

    private sealed record StockfishResponse(
        [property: JsonPropertyName("success")] bool Success,
        [property: JsonPropertyName("evaluation")] double? Evaluation,
        [property: JsonPropertyName("mate")] int? Mate,
        [property: JsonPropertyName("bestmove")] string? BestMove,
        [property: JsonPropertyName("continuation")] string? Continuation);
}

public partial class BoardSquareViewModel : ObservableObject
{
    private static readonly IBrush LightSquareBrush = Brush.Parse("#EEEED2");
    private static readonly IBrush DarkSquareBrush = Brush.Parse("#769656");
    private static readonly IBrush SelectedSquareBrush = Brush.Parse("#BACA44");
    private static readonly IBrush LegalLightSquareBrush = Brush.Parse("#D7E5A0");
    private static readonly IBrush LegalDarkSquareBrush = Brush.Parse("#A7C278");
    private static readonly IBrush LastLightSquareBrush = Brush.Parse("#F6F669");
    private static readonly IBrush LastDarkSquareBrush = Brush.Parse("#BACA44");
    private static readonly IBrush PremoveSquareBrush = Brush.Parse("#D08A54");
    private static readonly IReadOnlyDictionary<(PieceColor, PieceType), IImage> PieceImages =
        Enum.GetValues<PieceColor>()
            .SelectMany(color => Enum.GetValues<PieceType>().Select(type =>
                new KeyValuePair<(PieceColor, PieceType), IImage>(
                    (color, type), LoadPieceImage(color, type))))
            .ToDictionary(pair => pair.Key, pair => pair.Value);

    public int Square { get; }
    public string Name { get; }
    public IImage? PieceImage { get; }
    public string PieceColor { get; }
    public string FileCoordinate { get; }
    public string RankCoordinate { get; }
    public System.Windows.Input.ICommand SelectCommand { get; }
    public IBrush SquareBrush => IsSelected
        ? SelectedSquareBrush
        : IsPremoveSquare ? PremoveSquareBrush
        : IsLastMove ? (IsLight ? LastLightSquareBrush : LastDarkSquareBrush)
        : IsLegalDestination ? (IsLight ? LegalLightSquareBrush : LegalDarkSquareBrush)
        : IsLight ? LightSquareBrush : DarkSquareBrush;
    public IBrush CoordinateBrush => IsLight ? Brush.Parse("#526343") : Brush.Parse("#E7EBDD");
    public bool IsLight { get; }
    public bool IsLegalDestination { get; }
    public bool IsLastMove { get; }
    public bool IsPremoveSquare { get; }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(SquareBrush))]
    private bool _isSelected;

    public BoardSquareViewModel(int square, string name, ChessPiece? piece, bool isLight,
        string fileCoordinate, string rankCoordinate, System.Windows.Input.ICommand selectCommand,
        bool isSelected, bool isLegalDestination, bool isLastMove, bool isPremoveSquare)
    {
        Square = square;
        Name = name;
        IsLight = isLight;
        FileCoordinate = fileCoordinate;
        RankCoordinate = rankCoordinate;
        PieceColor = piece?.Color.ToString() ?? "";
        PieceImage = piece is null ? null : PieceImages[(piece.Color, piece.Type)];
        SelectCommand = selectCommand;
        IsSelected = isSelected;
        IsLegalDestination = isLegalDestination;
        IsLastMove = isLastMove;
        IsPremoveSquare = isPremoveSquare;
    }

    private static IImage LoadPieceImage(PieceColor color, PieceType type)
    {
        var colorSuffix = color == ChessEval.Core.PieceColor.White ? "w" : "b";
        var fileName = $"{type.ToString().ToLowerInvariant()}-{colorSuffix}.svg";
        var source = SvgSource.Load(
            $"avares://ChessEval/Assets/Pieces/{fileName}",
            new Uri("avares://ChessEval/"));
        return new SvgImage { Source = source };
    }
}

public sealed class BoardArrowViewModel
{
    public int FromSquare { get; }
    public int ToSquare { get; }
    public Geometry ArrowGeometry { get; }
    public IBrush ArrowBrush { get; }
    public bool IsStockfish { get; }
    public bool IsKnightMove { get; }

    public BoardArrowViewModel(
        int fromSquare,
        int toSquare,
        bool boardFlipped,
        bool isStockfish = false,
        bool isKnightMove = false)
    {
        FromSquare = fromSquare;
        ToSquare = toSquare;
        IsStockfish = isStockfish;
        IsKnightMove = isKnightMove;
        ArrowBrush = new SolidColorBrush(Color.Parse(isStockfish ? "#CC168BFF" : "#CC55C94A"));
        var fromFile = fromSquare % 8;
        var fromRank = fromSquare / 8;
        var toFile = toSquare % 8;
        var toRank = toSquare / 8;
        var startX = (boardFlipped ? 7 - fromFile : fromFile) * 72 + 36;
        var startY = (boardFlipped ? fromRank : 7 - fromRank) * 72 + 36;
        var endX = (boardFlipped ? 7 - toFile : toFile) * 72 + 36;
        var endY = (boardFlipped ? toRank : 7 - toRank) * 72 + 36;
        var distance = Math.Sqrt(Math.Pow(endX - startX, 2) + Math.Pow(endY - startY, 2));
        if (distance == 0)
        {
            ArrowGeometry = Geometry.Parse("M 0,0");
            return;
        }

        var isKnightL = isKnightMove &&
            (Math.Abs(toFile - fromFile) == 1 && Math.Abs(toRank - fromRank) == 2 ||
             Math.Abs(toFile - fromFile) == 2 && Math.Abs(toRank - fromRank) == 1);
        var bendX = isKnightL
            ? Math.Abs(toRank - fromRank) == 2 ? startX : endX
            : startX;
        var bendY = isKnightL
            ? Math.Abs(toRank - fromRank) == 2 ? endY : startY
            : startY;
        var lastSegmentX = endX - bendX;
        var lastSegmentY = endY - bendY;
        var lastSegmentLength = Math.Sqrt(lastSegmentX * lastSegmentX + lastSegmentY * lastSegmentY);
        var unitX = lastSegmentX / lastSegmentLength;
        var unitY = lastSegmentY / lastSegmentLength;
        var baseX = endX - unitX * 21;
        var baseY = endY - unitY * 21;
        var wingX = -unitY * 11;
        var wingY = unitX * 11;
        ArrowGeometry = Geometry.Parse(
            FormattableString.Invariant(
                $"M {startX} {startY} L {bendX} {bendY} L {baseX} {baseY} M {endX} {endY} L {baseX + wingX} {baseY + wingY} L {baseX - wingX} {baseY - wingY} Z"));
    }
}

public sealed record EvaluationHistoryEntry(string Fen, string Score, string Time);
