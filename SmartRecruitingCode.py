import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

resumes = pd.read_csv('resumes.csv')

job_description = "Looking for a data scientist with strong NLP and machine learning skills."

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(resumes['Resume_Text'])
job_vector = tfidf.transform([job_description])

similarity_scores = cosine_similarity(job_vector, tfidf_matrix)
resumes['TFIDF_Similarity'] = similarity_scores[0]

model = SentenceTransformer('all-MiniLM-L6-v2')
resume_embeddings = model.encode(resumes['Resume_Text'], convert_to_tensor=True)
job_embedding = model.encode([job_description], convert_to_tensor=True)

cosine_scores_bert = cosine_similarity(job_embedding, resume_embeddings)
resumes['BERT_Similarity'] = cosine_scores_bert[0]

resumes['Rank_TFIDF'] = resumes['TFIDF_Similarity'].rank(ascending=False)
resumes['Rank_BERT'] = resumes['BERT_Similarity'].rank(ascending=False)

top_candidates = resumes.sort_values(by='BERT_Similarity', ascending=False)
print("\nTop Candidates Based on BERT Similarity:\n")
print(top_candidates[['Name','Resume_Text','BERT_Similarity']])
