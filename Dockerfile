FROM python:3.13.5

WORKDIR /HouseRentPred

COPY requirements.txt .

RUN pip install fastapi
RUN pip install uvicorn
RUN pip install faiss-cpu
RUN pip install langchain
RUN pip install langchain-community
RUN pip install sentence-transformers
RUN pip install langchain_groq
RUN pip install pandas
RUN pip install seaborn


COPY . .

CMD ["python", "main.py"]

