Document-Based RAG Chatbot
A secure, private AI chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions strictly from your uploaded PDF documents. 
By grounding the AI in your specific data, it eliminates hallucinations and provides precise, source-backed answers.

Features
Strict Grounding: The AI answers ONLY from the provided PDF content. If the information isn't in the document, it will inform you rather than guessing.
Mood-Based Interaction: Customize the AI's personality (Sad, Angry, Sarcastic) to change the tone of the response.
Streamlit Interface: A clean, user-friendly web interface for a smooth chat experience.

Tech Stack
Language: Python
LLM: Google Gemini
Framework: LangChain
Vector Database: ChromaDB

How to Run
Clone the repository: ```bash git clone https://github.com/Mansi0712/RAG-Powered-Chatbot.git cd RAG-Powered-Chatbot
Install dependencies: pip install -r requirements.txt
Configure Environment: Create a .env file in the project root and add your Google Gemini API key:
  GOOGLE_API_KEY=your_actual_api_key_here
Run the script: python run app.py

How it Works
The application follows a RAG pipeline to ensure accuracy and relevance:
1.Your PDF is loaded and split into manageable semantic chunks.
2.These chunks are converted into numerical vectors using Google's embedding model and stored in ChromaDB.
3.When you ask a question, the system retrieves the most relevant document segments.
4.The LLM receives the question along with the retrieved context and generates an answer strictly constrained by that information.
