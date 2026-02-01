"""
Ollama server management utilities.

Provides TmuxOllamaManager for managing Ollama servers in tmux sessions.
"""

import socket
import subprocess
import time
from urllib.parse import urlparse

import requests

from config.settings import OLLAMA_URL


class TmuxOllamaManager:
    """Manages Ollama server lifecycle in tmux sessions."""

    def __init__(
        self,
        ollama_url: str = None,
        session_name: str = "ollama_server"
    ):
        """
        Initialize the Ollama manager.

        Args:
            ollama_url: URL where Ollama should run
            session_name: Name for the tmux session
        """
        self.ollama_url = ollama_url or OLLAMA_URL
        self.parsed_url = urlparse(self.ollama_url)
        self.host = self.parsed_url.hostname
        self.port = self.parsed_url.port
        self.session_name = session_name

    def install_ollama(self) -> bool:
        """Install Ollama using the official install script."""
        print("Installing Ollama...")
        try:
            install_cmd = "curl -fsSL https://ollama.ai/install.sh | sh"
            result = subprocess.run(
                install_cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            if result.returncode == 0:
                print("Ollama installed successfully")
                return True
            else:
                print(f"Error installing Ollama: {result.stderr}")
                return False
        except Exception as e:
            print(f"Exception during Ollama installation: {e}")
            return False

    def is_port_in_use(self) -> bool:
        """Check if the port is already in use."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                return s.connect_ex((self.host, self.port)) == 0
        except Exception as e:
            print(f"Error checking port: {e}")
            return False

    def is_server_responding(self) -> bool:
        """Check if Ollama server is responding."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            print(f"Server check error: {e}")
            return False

    def check_ollama_installed(self) -> bool:
        """Check if ollama is installed and install if not present."""
        try:
            result = subprocess.run(
                ["which", "ollama"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            if result.returncode == 0:
                return True

            print("Ollama not found. Attempting to install...")
            return self.install_ollama()

        except Exception as e:
            print(f"Error checking ollama installation: {e}")
            print("Attempting to install Ollama...")
            return self.install_ollama()

    def is_tmux_session_running(self) -> bool:
        """Check if tmux session exists."""
        try:
            result = subprocess.run(
                ["tmux", "has-session", "-t", self.session_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            return result.returncode == 0
        except FileNotFoundError:
            print("tmux not found. Please install tmux first.")
            return False

    def start_server(self, max_retries: int = 30, retry_delay: float = 2.0) -> None:
        """
        Start Ollama server in a tmux session if not already running.

        Args:
            max_retries: Maximum number of attempts to wait for server
            retry_delay: Seconds to wait between retries
        """
        if not self.check_ollama_installed():
            raise RuntimeError("Ollama is not installed. Please install it first.")

        if self.is_server_responding():
            print(f"Ollama server already running at {self.ollama_url}")
            return

        if self.is_port_in_use():
            print(f"Port {self.port} is in use but Ollama is not responding")
            if self.is_tmux_session_running():
                print(f"Killing existing tmux session: {self.session_name}")
                subprocess.run(["tmux", "kill-session", "-t", self.session_name])

        print(f"Starting Ollama server at {self.ollama_url} in tmux session '{self.session_name}'")

        try:
            subprocess.run([
                "tmux", "new-session",
                "-d",
                "-s", self.session_name,
                f"ollama serve --host {self.host} --port {self.port}"
            ], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error starting tmux session: {e}")
            raise RuntimeError("Failed to start tmux session")

        for i in range(max_retries):
            if self.is_server_responding():
                print(f"Ollama server started successfully in tmux session '{self.session_name}'")
                print(f"To view the server: tmux attach -t {self.session_name}")
                return
            print(f"Waiting for server to start (attempt {i+1}/{max_retries})...")
            time.sleep(retry_delay)

        self._capture_tmux_output()
        raise RuntimeError("Failed to start Ollama server. Check tmux session for details.")

    def _capture_tmux_output(self) -> None:
        """Capture and print tmux session output for debugging."""
        try:
            output = subprocess.run(
                ["tmux", "capture-pane", "-pt", self.session_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            print("Tmux session output:")
            print(output.stdout)
            if output.stderr:
                print("Tmux session errors:")
                print(output.stderr)
        except Exception as e:
            print(f"Error capturing tmux output: {e}")

    def stop_server(self) -> None:
        """Stop the Ollama server by killing the tmux session."""
        if self.is_tmux_session_running():
            print(f"Stopping Ollama server in tmux session '{self.session_name}'")
            subprocess.run(["tmux", "kill-session", "-t", self.session_name])
        else:
            print("No tmux session running")

    def cleanup(self) -> None:
        """Alias for stop_server for backwards compatibility."""
        self.stop_server()
