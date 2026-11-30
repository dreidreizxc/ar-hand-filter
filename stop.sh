#!/bin/bash
echo "========================================"
echo "  RetroLens AI - Stopping..."
echo "========================================"

# Kill any python process running main.py
pkill -f "python main.py" 2>/dev/null

echo "  Done."
sleep 1
