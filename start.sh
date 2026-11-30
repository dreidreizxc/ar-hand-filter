#!/bin/bash
echo "========================================"
echo "  AR Hand Filter  - Starting..."
echo "========================================"

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Run the application
python main.py

echo ""
echo "========================================"
echo " AR Hand Filter  - Stopped"
echo "========================================"
