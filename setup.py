
# setup.py - Python setup script for Windows users
import subprocess
import sys
import os

def run_command(command, description):
    print(f"\n{description}...")
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return False
    print("Done!")
    return True

def main():
    print("Setting up Legal AI Assistant...")

    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing Python dependencies"):
        return

    # Run preprocessing
    os.chdir("src")
    if not run_command("python preprocess.py", "Preprocessing dataset"):
        return

    # Train models (optional)
    print("\nTraining models (this may take some time)...")
    print("Skip training? (y/n): ", end="")
    skip = input().lower()

    if skip != 'y':
        if not run_command("python train.py", "Training models"):
            return

    # Return to main directory
    os.chdir("..")

    print("\nSetup complete!")
    print("Run the following to start the web app:")
    print("cd app && streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()
