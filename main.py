import os
import json
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# --- Imports IA & RAG ---
import tensorflow as tf
from openai import OpenAI
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

app = FastAPI(title="Insect Vision & RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "models/best_model_efficient_net_b0.keras"

try:
    insect_model = tf.keras.models.load_model(MODEL_PATH)
    print("Modèle d'insectes chargé avec succès.")
except Exception as e:
    print(f"Erreur lors du chargement du modèle Keras : {e}")
    insect_model = None

# REMPLACEZ CETTE LISTE par les vrais noms de vos classes (dans le même ordre que l'entraînement)
CLASS_NAMES = ["Aphid", "Fly", "Mite"]

client = OpenAI()

chroma_client = chromadb.PersistentClient(path="./data/chroma_db")

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.environ.get("OPENAI_API_KEY"),
    model_name="text-embedding-3-small"
)

# Chargement de la collection existante
text_collection = chroma_client.get_or_create_collection(
    name="pdf_texts",
    embedding_function=embedding_fn,
    metadata={"hnsw:space": "cosine"}
)

# Modèle Pydantic pour la requête RAG
class RAGQuery(BaseModel):
    question: str
    n_results: int = 3 # Nombre de documents à récupérer par défaut

@app.post("/predict-insect")
async def predict_insect(file: UploadFile = File(...)):
    if insect_model is None:
        raise HTTPException(status_code=500, detail="Le modèle Keras n'est pas chargé.")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Veuillez envoyer une image.")
    
    try:
        # Lecture de l'image en mémoire
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Prétraitement pour EfficientNetB0 (Redimensionnement 224x224 et conversion RGB)
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Ajout de la dimension batch (1, 224, 224, 3)
        img_array = np.expand_dims(img_rgb, axis=0)
        
        # Pré-traitement spécifique à EfficientNetB0 (met les pixels entre -1 et 1)
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
        
        # Prédiction
        predictions = insect_model.predict(img_array)
        predicted_class_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_index])
        
        # Récupération du nom de la classe
        if predicted_class_index < len(CLASS_NAMES):
            class_name = CLASS_NAMES[predicted_class_index]
        else:
            class_name = f"Classe inconnue ({predicted_class_index})"
            
        return {
            "prediction": class_name,
            "confidence": confidence,
            "all_scores": predictions[0].tolist()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")

@app.post("/ask-rag")
async def ask_rag(query_request: RAGQuery):
    try:
        question = query_request.question
        
        # 1. Recherche dans ChromaDB
        results = text_collection.query(
            query_texts=[question],
            n_results=query_request.n_results
        )
        
        # Vérification si on a trouvé des documents
        documents = results.get("documents", [[]])[0]
        if not documents:
            return {"answer": "Désolé, je n'ai trouvé aucune information pertinente dans la base de données.", "sources": []}
            
        # 2. Construction du contexte à envoyer à l'IA
        context = "\n\n---\n\n".join(documents)
        
        prompt = f"""You are an expert agricultural consultant specializing in crop pest management and field insect control. 

                Your goal is to help the user identify, manage, and treat insect-related issues in agricultural fields.

                Instructions:
                1. First, analyze the provided Context to answer the user's Question.
                2. If the Context contains the answer, base your response strictly on that information.
                3. If the Context does NOT contain sufficient information to answer the Question, DO NOT say you don't know. Instead, fall back on your general expert knowledge to provide a helpful, safe, and effective agricultural solution.

                Context:
                {context}

                Question: {question}
                """

        # 3. Génération de la réponse avec OpenAI
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Tu es un assistant utile et précis."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2 # Température basse pour rester factuel
        )
        
        answer = response.choices[0].message.content
        
        # 4. Retour de la réponse et des sources utilisées
        return {
            "answer": answer,
            "sources": documents,
            "metadata": results.get("metadatas", [[]])[0] # Pour afficher de quel PDF/Page ça vient
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur RAG : {str(e)}")