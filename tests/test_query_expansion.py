from app.query_expander import MockGenerativeModel

def test_expansion_adds_domain_terms():
    model = MockGenerativeModel()
    result = model.rewrite_query("How do language models retrieve and use external knowledge?")
    assert "RAG" in result or "retrieval" in result

def test_unexpanded_query_unchanged():
    model = MockGenerativeModel()
    result = model.rewrite_query("What is a sorting algorithm?")
    assert result == "What is a sorting algorithm?"