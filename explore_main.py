import tkinter as tk
from gui.views.main_window import Application

if __name__ == "__main__":
    """Launch the Neural Network Analyzer GUI."""
    # root is the main Tk window that owns every widget in the app.
    root = tk.Tk()
    # padding keeps the top-level frame inset from the window edges for breathing room.
    app = Application(root, padding="10")
    # fill="both" lets the frame stretch in X/Y; expand=True makes it claim extra space when the window grows.
    app.pack(fill="both", expand=True)
    root.mainloop()
