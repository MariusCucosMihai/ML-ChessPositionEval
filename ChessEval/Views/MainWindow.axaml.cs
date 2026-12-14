using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.VisualTree;
using ChessEval.ViewModels;

namespace ChessEval.Views;

public partial class MainWindow : Window
{
    public MainWindow()
    {
        InitializeComponent();
        AddHandler(InputElement.KeyDownEvent, OnKeyDown, RoutingStrategies.Tunnel, handledEventsToo: true);
    }

    private void OnKeyDown(object? sender, KeyEventArgs e)
    {
        var focusedVisual = e.Source as Visual;
        while (focusedVisual is not null)
        {
            if (focusedVisual is TextBox)
                return;
            focusedVisual = focusedVisual.GetVisualParent();
        }

        if (DataContext is not MainViewModel viewModel)
            return;

        if (e.Key == Key.Left && viewModel.CanNavigateBackward)
        {
            viewModel.PreviousMoveCommand.Execute(null);
            e.Handled = true;
        }
        else if (e.Key == Key.Right && viewModel.CanNavigateForward)
        {
            viewModel.NextMoveCommand.Execute(null);
            e.Handled = true;
        }
    }
}