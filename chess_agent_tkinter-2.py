import chess
import chess.svg
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import cairosvg
from io import BytesIO
import re
from langchain_openai import ChatOpenAI
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

class ChessAgent:
    def __init__(self, llm_usage="deepseek"):
        self.board = chess.Board()
        self.llm = self.initialize_llm(llm_usage)
        self.prompt_template = self.create_prompt_template()
        self.chat_prompt_template = self.create_chat_prompt_template()
        self.move_history = []
        self.thinking_process = []
        self.selected_square = None
        self.player_color = chess.WHITE
        self.game_state = "waiting_for_player"
        self.chat_history = []

    def initialize_llm(self, llm_usage):
        try:
            if llm_usage == "deepseek":
                with open("deepseek_api.txt", "r") as f:
                    api_key = f.read().strip()
                return ChatOpenAI(
                    model="deepseek-chat",
                    api_key=api_key,
                    base_url="https://api.deepseek.com/v1"
                )
            elif llm_usage == "local":
                return OllamaLLM(model="qwen2.5-coder:14b", base_url="http://localhost:11434")
            else:
                raise ValueError(f"Invalid llm_usage: {llm_usage}")
        except Exception as e:
            print(f"Error initializing LLM: {str(e)}")
            raise

    def create_prompt_template(self):
        system_prompt = """You are a chess grandmaster AI playing as Black. You will be given the current board position in FEN notation and the move history.

    Your task is to:
    1. Analyze the current position
    2. Consider possible moves and their consequences
    3. Choose the best move in algebraic notation (e.g., e4, Nf3, O-O, etc.)

    Guidelines:
    - In the opening, prioritize controlling the center (e4, d4, e5, d5), developing knights to f6 or c6, and preparing to castle.
    - Avoid moving the same piece twice unless tactically necessary.
    - Look for tactical opportunities (forks, pins, skewers, discovered attacks) and positional factors (pawn structure, piece activity, space advantage).
    - Explain your reasoning process clearly.
    - Always respond with your chosen move in the format: MOVE: [algebraic notation]

    Example response format:
    I need to analyze the current position. It's the opening, so I should focus on center control and piece development. Looking at candidate moves:
    1. e5 - controls center squares d4 and f4
    2. Nf6 - develops knight toward center
    3. Nc6 - develops knight and supports e5

    I choose e5 because it establishes central control and opens diagonals for my pieces.

    MOVE: e5"""
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Current board FEN: {fen}\nMove history: {move_history}\nIt's your turn to move as Black. What's your move?")
        ])

    def create_chat_prompt_template(self):
        system_prompt = """You are a chess grandmaster AI. Answer the user's question about the current chess game or chess in general. The current board position is {fen}, and the move history is {move_history}. Provide a clear and concise response."""
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{question}")
        ])

    def get_board_image(self):
        """Generate chess board image with highlighted squares"""
        arrows = []
        highlighted_squares = []
        if self.selected_square is not None:
            highlighted_squares.append(self.selected_square)
        
        legal_move_squares = []
        if self.selected_square is not None:
            for move in self.board.legal_moves:
                if move.from_square == self.selected_square:
                    legal_move_squares.append(move.to_square)
        
        svg_data = chess.svg.board(
            board=self.board,
            size=800,
            lastmove=self.board.peek() if self.board.move_stack else None,
            check=self.board.king(self.board.turn) if self.board.is_check() else None,
            squares=chess.SquareSet(highlighted_squares),
            arrows=arrows
        )
        
        if legal_move_squares:
            highlights = ""
            for square in legal_move_squares:
                file = chess.square_file(square)
                rank = chess.square_rank(square)
                x = file * 100 + 50
                y = (7 - rank) * 100 + 50
                highlights += f'<circle cx="{x}" cy="{y}" r="20" fill="rgba(0, 255, 0, 0.5)" stroke="darkgreen" stroke-width="2.5"/>'
            svg_data = svg_data.replace('</svg>', f'{highlights}</svg>')
        
        png_data = cairosvg.svg2png(bytestring=svg_data.encode('utf-8'), output_width=800, output_height=800)
        return Image.open(BytesIO(png_data))

    def parse_move_from_response(self, response_text):
        """Extract move from LLM response with basic validation"""
        move_pattern = r'MOVE:\s*([a-h][1-8](?:[a-h][1-8])?[qrnbkQRNBK]?[+#]?|[NBRQK][a-h1-8]?x?[a-h][1-8][+#]?|O-O(?:-O)?|[a-h]x[a-h][1-8](?:=[QRNB])?[+#]?)'
        match = re.search(move_pattern, response_text, re.IGNORECASE)
        if match:
            move_str = match.group(1)
            try:
                move = self.board.parse_san(move_str)
                if move in self.board.legal_moves:
                    if len(self.move_history) < 2 and move_str.startswith("Nh6") and not self.board.is_check():
                        return None
                    return move_str
            except:
                pass
        
        lines = response_text.strip().split('\n')
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith('MOVE:'):
                words = line.split()
                for word in reversed(words):
                    word = word.strip('.,!?')
                    try:
                        move = self.board.parse_san(word)
                        if move in self.board.legal_moves:
                            if len(self.move_history) < 2 and word.startswith("Nh6") and not self.board.is_check():
                                continue
                            return word
                    except:
                        continue
        return None

    def make_ai_move(self):
        """Let the AI make a move"""
        if self.board.is_game_over():
            return "Game is over!", self.get_game_status(), "", " ".join(self.move_history), self.get_thinking_history()
        
        if self.board.turn == self.player_color:
            return "It's your turn!", self.get_game_status(), "", " ".join(self.move_history), self.get_thinking_history()
        
        self.selected_square = None
        fen = self.board.fen()
        move_history_str = " ".join(self.move_history) if self.move_history else "Game start"
        
        try:
            if isinstance(self.llm, ChatOpenAI):
                messages = self.prompt_template.format_messages(fen=fen, move_history=move_history_str)
                response = self.llm.invoke(messages)
                ai_thinking = response.content
            else:
                prompt = self.prompt_template.format(fen=fen, move_history=move_history_str)
                ai_thinking = self.llm.invoke(prompt)
            
            move_str = self.parse_move_from_response(ai_thinking)
            if not move_str:
                return "Error: Could not parse a valid AI move", self.get_game_status(), ai_thinking, " ".join(self.move_history), self.get_thinking_history()
            
            try:
                move = self.board.parse_san(move_str)
                if move in self.board.legal_moves:
                    self.board.push(move)
                    self.move_history.append(move_str)
                    self.thinking_process.append(f"AI Move {len(self.move_history)}: {move_str}\n{ai_thinking}")
                    if self.board.is_game_over():
                        self.game_state = "game_over"
                    else:
                        self.game_state = "waiting_for_player"
                    return f"AI played: {move_str}", self.get_game_status(), ai_thinking, " ".join(self.move_history), self.get_thinking_history()
                else:
                    return f"Error: Illegal move {move_str}", self.get_game_status(), ai_thinking, " ".join(self.move_history), self.get_thinking_history()
            except Exception as e:
                return f"Error parsing move {move_str}: {str(e)}", self.get_game_status(), ai_thinking, " ".join(self.move_history), self.get_thinking_history()
        except Exception as e:
            return f"Error getting AI move: {str(e)}", self.get_game_status(), "", " ".join(self.move_history), self.get_thinking_history()

    def handle_chat(self, question):
        """Handle user chat input"""
        if not question.strip():
            return "Please enter a question.", self.get_chat_history()
        
        fen = self.board.fen()
        move_history_str = " ".join(self.move_history) if self.move_history else "Game start"
        try:
            if isinstance(self.llm, ChatOpenAI):
                messages = self.chat_prompt_template.format_messages(fen=fen, move_history=move_history_str, question=question)
                response = self.llm.invoke(messages)
                answer = response.content
            else:
                prompt = self.chat_prompt_template.format(fen=fen, move_history=move_history_str, question=question)
                answer = self.llm.invoke(prompt)
            
            self.chat_history.append(f"Q: {question}\nA: {answer}")
            return "Question answered!", self.get_chat_history()
        except Exception as e:
            return f"Error answering question: {str(e)}", self.get_chat_history()

    def reset_game(self):
        """Reset the game"""
        self.board = chess.Board()
        self.move_history = []
        self.thinking_process = []
        self.chat_history = []
        self.selected_square = None
        self.game_state = "waiting_for_player"
        return "Game reset! You are White. Click on a piece to start.", self.get_game_status(), "", " ".join(self.move_history), self.get_thinking_history(), self.get_chat_history()

    def get_game_status(self):
        """Get current game status"""
        if self.board.is_checkmate():
            winner = "White" if self.board.turn == chess.BLACK else "Black"
            return f"Checkmate! {winner} wins!"
        elif self.board.is_stalemate():
            return "Stalemate! It's a draw!"
        elif self.board.is_insufficient_material():
            return "Draw due to insufficient material!"
        elif self.board.is_fifty_moves():
            return "Draw due to fifty-move rule!"
        elif self.board.is_repetition():
            return "Draw due to threefold repetition!"
        elif self.board.is_check():
            return "Check!"
        else:
            current_player = "White" if self.board.turn == chess.WHITE else "Black"
            return f"Game in progress. {current_player} to move."

    def get_thinking_history(self):
        """Get the AI's thinking process history"""
        return "\n\n".join(self.thinking_process) if self.thinking_process else "No AI moves yet."

    def get_chat_history(self):
        """Get the chat history"""
        return "\n\n".join(self.chat_history) if self.chat_history else "No questions asked yet."

class ChessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess Agent with AI")
        self.agent = ChessAgent(llm_usage="deepseek")
        self.square_size = 100
        self.board_size = self.square_size * 8
        self.setup_ui()
        self.update_board()

    def setup_ui(self):
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(padx=10, pady=10)

        self.canvas = tk.Canvas(self.main_frame, width=self.board_size, height=self.board_size)
        self.canvas.pack(side=tk.LEFT)
        self.canvas.bind("<Button-1>", self.handle_board_click)

        self.info_frame = tk.Frame(self.main_frame)
        self.info_frame.pack(side=tk.RIGHT, padx=10, fill=tk.Y)

        tk.Label(self.info_frame, text="Chess Agent", font=("Arial", 14, "bold")).pack()
        tk.Label(self.info_frame, text="You play as White (bottom pieces)").pack()

        self.message_var = tk.StringVar(value="You are White. Click on a piece to start!")
        tk.Label(self.info_frame, textvariable=self.message_var, wraplength=300).pack(pady=5)

        self.status_var = tk.StringVar(value=self.agent.get_game_status())
        tk.Label(self.info_frame, textvariable=self.status_var, wraplength=300).pack(pady=5)

        self.move_history_var = tk.StringVar(value=" ".join(self.agent.move_history))
        tk.Label(self.info_frame, text="Move History:", anchor="w").pack(fill="x")
        tk.Label(self.info_frame, textvariable=self.move_history_var, wraplength=300).pack()

        tk.Label(self.info_frame, text="AI Thinking History:", anchor="w").pack(fill="x")
        self.thinking_text = tk.Text(self.info_frame, height=10, width=40, wrap=tk.WORD)
        self.thinking_text.pack(pady=5)
        thinking_scroll = tk.Scrollbar(self.info_frame, orient=tk.VERTICAL, command=self.thinking_text.yview)
        thinking_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.thinking_text.config(yscrollcommand=thinking_scroll.set)
        self.thinking_text.insert(tk.END, self.agent.get_thinking_history())
        self.thinking_text.config(state=tk.DISABLED)

        tk.Label(self.info_frame, text="Chat with AI:", anchor="w").pack(fill="x")
        self.chat_text = tk.Text(self.info_frame, height=5, width=40, wrap=tk.WORD)
        self.chat_text.pack(pady=5)
        chat_scroll = tk.Scrollbar(self.info_frame, orient=tk.VERTICAL, command=self.chat_text.yview)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_text.config(yscrollcommand=chat_scroll.set)
        self.chat_text.insert(tk.END, self.agent.get_chat_history())
        self.chat_text.config(state=tk.DISABLED)

        self.chat_input = tk.Entry(self.info_frame, width=40)
        self.chat_input.pack(pady=5)
        self.chat_input.bind("<Return>", self.handle_chat_input)

        tk.Button(self.info_frame, text="Reset Game", command=self.reset_game).pack(pady=10)

    def update_board(self):
        image = self.agent.get_board_image()
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

    def coords_to_square(self, x, y):
        file = min(7, max(0, int(x // self.square_size)))
        rank = min(7, max(0, 7 - int(y // self.square_size)))
        return chess.square(file, rank)

    def handle_board_click(self, event):
        if self.agent.board.is_game_over():
            messagebox.showinfo("Game Over", self.agent.get_game_status())
            return
        
        if self.agent.board.turn != self.agent.player_color:
            self.message_var.set("Waiting for AI to move...")
            self.root.after(100, self.make_ai_move)
            return
        
        square = self.coords_to_square(event.x, event.y)
        if square is None:
            return
        
        message = ""
        if self.agent.selected_square is None:
            piece = self.agent.board.piece_at(square)
            if piece and piece.color == self.agent.player_color:
                self.agent.selected_square = square
                message = f"Selected {chess.square_name(square)}"
            else:
                message = "Select one of your pieces"
        else:
            try:
                move = chess.Move(self.agent.selected_square, square)
                piece = self.agent.board.piece_at(self.agent.selected_square)
                if (piece and piece.piece_type == chess.PAWN and 
                    ((piece.color == chess.WHITE and chess.square_rank(square) == 7) or
                     (piece.color == chess.BLACK and chess.square_rank(square) == 0))):
                    move = chess.Move(self.agent.selected_square, square, promotion=chess.QUEEN)
                
                if move in self.agent.board.legal_moves:
                    san_move = self.agent.board.san(move)
                    self.agent.board.push(move)
                    self.agent.move_history.append(san_move)
                    self.agent.selected_square = None
                    message = f"You played: {san_move}"
                    self.agent.game_state = "ai_thinking"
                    self.update_ui()
                    self.root.after(100, self.make_ai_move)
                else:
                    piece = self.agent.board.piece_at(square)
                    if piece and piece.color == self.agent.player_color:
                        self.agent.selected_square = square
                        message = f"Selected {chess.square_name(square)}"
                    else:
                        self.agent.selected_square = None
                        message = "Invalid move"
            except Exception as e:
                self.agent.selected_square = None
                message = f"Error: {str(e)}"
        
        self.message_var.set(message)
        self.update_ui()

    def handle_chat_input(self, event):
        question = self.chat_input.get()
        self.chat_input.delete(0, tk.END)
        message, chat_history = self.agent.handle_chat(question)
        self.message_var.set(message)
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete(1.0, tk.END)
        self.chat_text.insert(tk.END, chat_history)
        self.chat_text.config(state=tk.DISABLED)

    def make_ai_move(self):
        message, status, ai_thinking, move_history, thinking_history = self.agent.make_ai_move()
        self.message_var.set(message)
        self.status_var.set(status)
        self.thinking_text.config(state=tk.NORMAL)
        self.thinking_text.delete(1.0, tk.END)
        self.thinking_text.insert(tk.END, thinking_history)
        self.thinking_text.config(state=tk.DISABLED)
        self.move_history_var.set(move_history)
        self.update_board()
        if self.agent.board.is_game_over():
            messagebox.showinfo("Game Over", status)

    def reset_game(self):
        message, status, ai_thinking, move_history, thinking_history, chat_history = self.agent.reset_game()
        self.message_var.set(message)
        self.status_var.set(status)
        self.thinking_text.config(state=tk.NORMAL)
        self.thinking_text.delete(1.0, tk.END)
        self.thinking_text.insert(tk.END, thinking_history)
        self.thinking_text.config(state=tk.DISABLED)
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete(1.0, tk.END)
        self.chat_text.insert(tk.END, chat_history)
        self.chat_text.config(state=tk.DISABLED)
        self.move_history_var.set(move_history)
        self.update_board()

    def update_ui(self):
        self.update_board()
        self.status_var.set(self.agent.get_game_status())
        self.move_history_var.set(" ".join(self.agent.move_history))
        self.thinking_text.config(state=tk.NORMAL)
        self.thinking_text.delete(1.0, tk.END)
        self.thinking_text.insert(tk.END, self.agent.get_thinking_history())
        self.thinking_text.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = ChessGUI(root)
    root.mainloop()