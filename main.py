import os
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import json
import multiprocessing as mp
import uvicorn

class RealEstateData(BaseModel):
    # Define the fields for the real estate data here
    bhk: int
    size: float
    floor: str
    furnishing_status: str
    bathroom: int
    city: str
    dataset_path: str = './ML_layer/House_Rent_Dataset.csv'  # Default path to dataset
    data_dir: str = './RAG_layer/data'  # Default path to RAG data directory
    


app=FastAPI()

@app.post("/")
def read_root(flat :RealEstateData):
# if __name__ == "__main__":
    test_data=pd.DataFrame({
        'BHK':[flat.bhk],
        'Size':[flat.size],
        'Floor':[flat.floor],
        'Furnishing Status':[flat.furnishing_status],
        'Bathroom':[flat.bathroom],
        'City':[flat.city]
    })
    


    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    mp.set_start_method("spawn", force=True)

    from RAG_layer.mainRetreiverPipeline import RAGSearch
    from ML_layer.ML_pred import predict_rent

    rent=predict_rent(flat.dataset_path, df_test=test_data)
    rag_search = RAGSearch(data_path=flat.data_dir)
    # rent=predict_rent()
    # rag_search = RAGSearch("./RAG_layer/data")

    query = f"""Given: \n- Model predictions that is Predicted Rent {rent} INR per month based on user requirements. 
        - Retrieved documents 
        - User investment context\n\nTask:
        Generate an investment explanation narrative suitable for a non-technical investor.  
        Do NOT speculate beyond the provided documents."""
    investment_explanation = rag_search.search_results(query, top_k=5)
    # print("Investment Explanation:", investment_explanation) 

    query = f"""Given: \n- Model predictions that is Predicted Rent {rent} INR per month based on user requirements. 
        - Retrieved documents 
        - User investment context\n\nTask:
         Extract the
           - Investment drivers  
        Do NOT speculate beyond the provided documents."""
    investment_drivers = rag_search.search_results(query, top_k=5)
    # print("Investment Drivers:", investment_drivers)

    query = f"""Given: \n- Model predictions that is Predicted Rent {rent} INR per month based on user requirements. 
        - Retrieved documents 
        - User investment context\n\nTask:
         Extract the
           - Investment risks
        Do NOT speculate beyond the provided documents."""
    investment_risks = rag_search.search_results(query, top_k=5)
    # print("Investment Risks:", investment_risks)

    query = f"""Given: \n- Model predictions that is Predicted Rent {rent} INR per month based on user requirements. 
        - Retrieved documents 
        - User investment context\n\nTask:
         Extract the
           - Key assumptions
        Do NOT speculate beyond the provided documents."""
    key_assumptions = rag_search.search_results(query, top_k=5)
    # print("Key Assumptions:", key_assumptions)

    query = f"""Given: \n- Model predictions that is Predicted Rent {rent} INR per month based on user requirements. 
        - Retrieved documents 
        - User investment context\n\nTask:
         Clearly state limitations and uncertainty. 
        Do NOT speculate beyond the provided documents."""
    limitations_and_uncertainty = rag_search.search_results(query, top_k=5)
    # print("Limitations and Uncertainty:", limitations_and_uncertainty)


    output= {
        "input_data": flat.dict(),
        "predicted_rent": float(rent[0]),
        "investment_explanation": str(investment_explanation),
        "investment_drivers": str(investment_drivers),
        "investment_risks": str(investment_risks),
        "key_assumptions": str(key_assumptions),
        "limitations_and_uncertainty": str(limitations_and_uncertainty)
    }

    output=json.dumps(output, indent=4)

    return output



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

          

