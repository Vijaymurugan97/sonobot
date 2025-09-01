#!/usr/bin/env python3
"""
SonoBot Quickstart Script
Helps users set up and run SonoBot quickly.
"""

import os
import sys
import subprocess
from pathlib import Path

# Disable SSL verification for Hugging Face downloads
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"STDOUT: {e.stdout}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False

def main():
    print("🤖 SonoBot Quickstart")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Create directories
    os.makedirs("data/docs", exist_ok=True)
    os.makedirs("indices/faiss", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print("✅ Created necessary directories")
    
    # Copy environment file
    if not os.path.exists(".env"):
        if os.path.exists(".env.example"):
            import shutil
            shutil.copy(".env.example", ".env")
            print("✅ Created .env file from .env.example")
        else:
            print("⚠️  .env.example not found, you may need to create .env manually")
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("❌ Failed to install dependencies. Please check your Python environment.")
        return False
    
    # Check if we have any documents
    docs_dir = Path("data/docs")
    md_files = list(docs_dir.glob("*.md"))
    
    if not md_files:
        print("\n📄 No Markdown files found in data/docs/")
        print("   Please add some .md files to data/docs/ before continuing")
        return False
    
    print(f"✅ Found {len(md_files)} Markdown files")
    
    # Build index
    if not run_command(
        "python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss",
        "Building search index"
    ):
        print("❌ Failed to build index")
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\n🚀 To start SonoBot:")
    print("   streamlit run src/sonobot/app/streamlit_app.py")
    print("\n📚 Or run the indexer manually:")
    print("   python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss")
    
    # Ask if user wants to start the app
    try:
        start_app = input("\n❓ Start the Streamlit app now? (y/N): ").lower().strip()
        if start_app in ['y', 'yes']:
            print("\n🚀 Starting SonoBot...")
            subprocess.run("cd src && streamlit run sonobot/app/streamlit_app.py", shell=True)
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    
    return True

if __name__ == "__main__":
    main()
