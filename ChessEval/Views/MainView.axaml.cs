using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using ChessEval.ViewModels;

namespace ChessEval.Views;

public partial class MainView : UserControl
{
    private int? _dragFromSquare;
    private int? _arrowFromSquare;
    private Point _dragStart;
    private IPointer? _activePointer;
    private bool _isDragging;

    public MainView()
    {
        InitializeComponent();
        SizeChanged += (_, _) => UpdateViewport();
        DataContextChanged += (_, _) => UpdateViewport();
        BoardInputSurface.AddHandler(InputElement.PointerPressedEvent, OnBoardPointerPressed,
            RoutingStrategies.Bubble, handledEventsToo: true);
        BoardInputSurface.AddHandler(InputElement.PointerMovedEvent, OnBoardPointerMoved,
            RoutingStrategies.Bubble, handledEventsToo: true);
        BoardInputSurface.AddHandler(InputElement.PointerReleasedEvent, OnBoardPointerReleased,
            RoutingStrategies.Bubble, handledEventsToo: true);
    }

    private void UpdateViewport()
    {
        if (DataContext is MainViewModel viewModel)
            viewModel.UpdateViewportWidth(Bounds.Width);
    }

    private void OnBoardPointerPressed(object? sender, PointerPressedEventArgs e)
    {
        if (DataContext is not MainViewModel viewModel)
            return;

        var square = GetSquareAt(e.GetPosition(BoardInputSurface), viewModel);
        if (square is null)
            return;

        var properties = e.GetCurrentPoint(BoardInputSurface).Properties;
        if (properties.IsRightButtonPressed)
        {
            _arrowFromSquare = square;
            _activePointer = e.Pointer;
            _dragStart = e.GetPosition(BoardInputSurface);
            e.Pointer.Capture(BoardInputSurface);
            e.Handled = true;
            return;
        }

        if (!properties.IsLeftButtonPressed && e.Pointer.Type != PointerType.Touch)
            return;

        _dragFromSquare = square;
        _activePointer = e.Pointer;
        _dragStart = e.GetPosition(BoardInputSurface);
        _isDragging = false;
        e.Pointer.Capture(BoardInputSurface);
        e.Handled = true;
    }

    private void OnBoardPointerMoved(object? sender, PointerEventArgs e)
    {
        if (_activePointer != e.Pointer || (_dragFromSquare is null && _arrowFromSquare is null))
            return;

        var point = e.GetPosition(BoardInputSurface);
        var dragVector = point - _dragStart;
        if (!_isDragging && Math.Sqrt(dragVector.X * dragVector.X + dragVector.Y * dragVector.Y) >= 5)
        {
            _isDragging = true;
            if (_dragFromSquare is int from && DataContext is MainViewModel viewModel)
            {
                var piece = viewModel.BoardSquares.FirstOrDefault(
                    square => square.Square == from);
                DragPiecePreview.Source = piece?.PieceImage;
                DragPiecePreview.IsVisible = piece?.PieceImage is not null;
            }
        }

        if (_isDragging)
        {
            Canvas.SetLeft(DragPiecePreview, point.X - DragPiecePreview.Width / 2);
            Canvas.SetTop(DragPiecePreview, point.Y - DragPiecePreview.Height / 2);
        }
    }

    private void OnBoardPointerReleased(object? sender, PointerReleasedEventArgs e)
    {
        if (_activePointer != e.Pointer || DataContext is not MainViewModel viewModel)
            return;

        var target = GetSquareAt(e.GetPosition(BoardInputSurface), viewModel);
        if (_arrowFromSquare is int arrowFrom && target is int arrowTo && _isDragging)
        {
            viewModel.ToggleArrow(arrowFrom, arrowTo);
        }
        else if (_dragFromSquare is int from && target is int to)
        {
            if (_isDragging)
                viewModel.MoveFromDrag(from, to);
            else if (viewModel.BoardSquares.FirstOrDefault(square => square.Square == from) is { } square)
                viewModel.SelectSquareCommand.Execute(square);
        }

        e.Pointer.Capture(null);
        DragPiecePreview.IsVisible = false;
        DragPiecePreview.Source = null;
        _dragFromSquare = null;
        _arrowFromSquare = null;
        _activePointer = null;
        _isDragging = false;
        e.Handled = true;
    }

    private int? GetSquareAt(Point point, MainViewModel viewModel)
    {
        if (point.X < 0 || point.Y < 0 ||
            point.X >= BoardInputSurface.Bounds.Width || point.Y >= BoardInputSurface.Bounds.Height)
            return null;

        var file = Math.Clamp((int)(point.X * 8 / BoardInputSurface.Bounds.Width), 0, 7);
        var rank = Math.Clamp((int)(point.Y * 8 / BoardInputSurface.Bounds.Height), 0, 7);
        var index = rank * 8 + file;
        return index < viewModel.BoardSquares.Count ? viewModel.BoardSquares[index].Square : null;
    }
}