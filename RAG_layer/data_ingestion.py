import os
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, WebBaseLoader
from pathlib import Path



def load_all_data(data_dir):
    all_documents = []
    data_dir = Path(data_dir)
    
    # Find all PDF files recursively
    pdf_files = list(data_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")
    
    #Ingest PDFs
    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()
            # Add source information to metadata
            for doc in documents:
                doc.metadata['source_file'] = pdf_file.name
                doc.metadata['file_type'] = 'pdf'
                doc.page_content = doc.page_content.replace('\xa0',' ')
                # doc.page_content = doc.page_content.replace('\n',' ')
            
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} pages from pdfs")
            
        except Exception as e:
            print(f"Error: {e}")


    # Find all CSV files recursively
    csv_files = list(data_dir.glob("**/*.csv"))
    print(f"\nFound {len(csv_files)} CSV files to process")

    #Ingest CSVs
    for csv_file in csv_files:
        print(f"\nProcessing: {csv_file.name}")
        try:
            loader = CSVLoader(file_path=str(csv_file))
            documents = loader.load()
            # Add source information to metadata
            for doc in documents:
                doc.metadata['source_file'] = csv_file.name
                doc.metadata['file_type'] = 'csv'
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} records from csvs")
        except Exception as e:
            print(f"Error: {e}")     


    #Read links from links.txt
    f=open('./RAG_layer/data/links.txt','r')
    links = f.read().splitlines()
    f.close()

    #Ingest Websites
    if links:
        print(f"\nScraping websites")
        try:
            loader = WebBaseLoader(links)
            documents = loader.load()
            # for doc in documents:
                # doc.page_content=doc.page_content.replace(u'\n',' ')
            all_documents.extend(documents)
            print(f"Loaded {len(documents)} from websites \n")
        except Exception as e:
            print(f"Error: {e}")    
       
    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents        



