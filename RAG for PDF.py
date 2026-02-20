import pandas as pd
import numpy as np
import PyPDF2
import pickle
import faiss
from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def vectoring_pdf(path_of_pdf):
    print("used PDF Path here:", path_of_pdf)
    with open(path_of_pdf, 'rb') as s: #rb - read binary
        reading_pdf = PyPDF2.PdfReader(s) #reads the pdf file and store it in the readind_pdf
        total_pages = len(reading_pdf.pages)
    