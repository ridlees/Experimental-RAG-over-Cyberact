# Experimental RAG over Cyberact

The goal of this was to try to build a RAG over cyberact, so you could search it without giving your data to third party. Don't know if it works with enough precision.

## Used tools:
- FAISS
- Streamlit
- Ollama handling `llama3.1:8b-instruct-q4_K_M`

## Instalation

1. Download this folder (Click on the green Code button, then download as ZIP)
2. Extract this folder to some folder in your computer

3. Download [Ollama](https://ollama.com) 
4. Download [Python](https://www.python.org/downloads/) (version up 3.11 should work)
5. Open your terminal and navigate to your folder with RAG (using the `cd` command)
6. Run `pip3 install -r requirements.txt` (This will install all the libraries used by the python code)

## Usage

1. Open your terminal and run `ollama run llama3.1:8b-instruct-q4_K_M`. It will download 4 GB model to your computer that handles summarisation. It can take some time. If you see `>> Send a message (/? for help)`, the model is ready to be used.
2. Open another window of your terminal, navigate to your folder using the `cd` and then
3. Run `streamlit run main.py` This will open a browser window that opens your AI assistant.

> When you want to exit, go to the terminal windows and press Control + c in the one with streamlit and control + d in the one with Ollama.

> The code comes with vector folder. If there is a issue with the vector, delete the `vectorstore` folder and run the streamlit.

## Let me know if anything breaks or straight up doesn't work
(It would be probably simpler to set up Obsidian, make the pdfs into markdown files and connect to Ollama for processing :D)


