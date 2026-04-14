from operator import index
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
        print(f"Pages present in the PDF: {total_pages}")
        
        texts = []
        for page_no, page_content in enumerate(reading_pdf.pages):
            text_extraction = page_content.extract_text()
            texts.append({
                'text': text_extraction,
                'page_number': page_no + 1
            })
        combined_texts = ''.join([i['text'] for i in texts])
        print(f"Text present in pdf as a length: {len(combined_texts):,} characters")
        avg_char_per_page = len(combined_texts) // total_pages
        print(f"Average characters per page: {avg_char_per_page}")

        

        creating_chunks = []
        small_chunks = []

        for i in range(0,len(combined_texts),400):
            chunk_separating = combined_texts[i : i+500]
            creating_chunks.append(chunk_separating)

            finding_page = min((i // avg_char_per_page) + 1, total_pages) # (0 // 1242) + 1
            small_chunks.append({'Position' : i, 'Aprox_page_no': finding_page})


        print(f"Length of chunks: {len(creating_chunks)}")

        embeddings = []
        response = client.embeddings.create(
            input=creating_chunks,
            model="text-embedding-3-small"
        )
        embeddings_list = [item.embedding for item in response.data]

        print("Total embeddings:", len(embeddings_list))  # debug

        embeddings = np.array(embeddings_list).astype('float32')

        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)



    # Save to files
        print(" Saving All into files...")
        faiss.write_index(index, "vectors.index")
        with open("chunks.pkl", "wb") as f:
             pickle.dump({
                'chunks': creating_chunks,
                'metadata': small_chunks,
                'total_pages': total_pages
             }, f)
        
        return embeddings, creating_chunks

if __name__ == "__main__":
    # Converting PDF to vectors (run this once)
    pdf_path = r"C:\Users\Sachin\Desktop\RAG project\Zero to One.pdf"  
    vectoring_pdf(pdf_path)

    print("\nSetup completed \nReady to Go...!")
    print("")
       
    