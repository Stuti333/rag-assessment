from app.embeddings import EmbeddingModel

def test_embedding_dimension():
    model = EmbeddingModel()
    result = model.encode(["test sentence"])
    assert result.shape == (1, 768)