#!/bin/bash
#
# Convert NSys .nsys-rep files to SQLite databases
#
# Usage:
#   bash nsys_to_sqlite.sh [profile_dir] [output_dir]
#

PROFILE_DIR=${1:-"nsys_profiles"}
OUTPUT_DIR=${2:-"sqlite_dbs"}

mkdir -p "$OUTPUT_DIR"

echo "Converting NSys profiles to SQLite..."
echo "Profile directory: $PROFILE_DIR"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Find all .nsys-rep files
for nsys_file in "$PROFILE_DIR"/*.nsys-rep; do
    if [ -f "$nsys_file" ]; then
        basename=$(basename "$nsys_file" .nsys-rep)
        output_file="$OUTPUT_DIR/${basename}.sqlite"
        
        echo "Converting: $basename"
        
        # Use nsys export to create SQLite database
        nsys export \
            --type sqlite \
            --output "$output_file" \
            "$nsys_file"
        
        if [ -f "$output_file" ]; then
            echo "  ✓ Created: $output_file"
        else
            echo "  ✗ Failed to create SQLite database"
        fi
        echo ""
    fi
done

echo "Conversion complete!"
echo "SQLite databases saved in: $OUTPUT_DIR"

