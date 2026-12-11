"""API serializers and error mapping for retrieval."""

from rest_framework import serializers
from rest_framework.exceptions import APIException

from .types import STRATEGIES


class RetrievalUnavailable(APIException):
    status_code = 503
    default_detail = "Retrieval is temporarily unavailable."
    default_code = "retrieval_unavailable"


class RetrievalRequestSerializer(serializers.Serializer):
    query = serializers.CharField(max_length=1000, trim_whitespace=True)
    top_k = serializers.IntegerField(min_value=1, max_value=50, required=False)
    strategy = serializers.ChoiceField(choices=STRATEGIES, required=False)
    document_id = serializers.IntegerField(min_value=1, required=False)
    page_number = serializers.IntegerField(min_value=1, required=False)
    min_score = serializers.FloatField(
        min_value=0.0, max_value=1.0, required=False
    )


class RetrievalCitationSerializer(serializers.Serializer):
    citation_id = serializers.CharField()
    chunk_id = serializers.CharField()
    document_id = serializers.IntegerField()
    document_name = serializers.CharField(allow_blank=True)
    claim_id = serializers.IntegerField()
    page_number = serializers.IntegerField()
    document_type = serializers.CharField(allow_blank=True)
    score = serializers.FloatField()
    snippet = serializers.CharField()


class RetrievalMatchSerializer(serializers.Serializer):
    chunk_id = serializers.CharField()
    document_id = serializers.IntegerField()
    document_name = serializers.CharField(allow_blank=True)
    claim_id = serializers.IntegerField()
    page_number = serializers.IntegerField()
    document_type = serializers.CharField(allow_blank=True)
    chunk_index = serializers.IntegerField()
    score = serializers.FloatField()
    dense_score = serializers.FloatField(allow_null=True)
    sparse_score = serializers.FloatField(allow_null=True)
    rerank_score = serializers.FloatField(allow_null=True)
    snippet = serializers.CharField()
    source = serializers.CharField()


class RetrievalResponseSerializer(serializers.Serializer):
    """
    Retrieval response.

    ``tenant_id`` is deliberately absent: the caller already knows its tenant
    and the API never reflects security context back as a mutable value.
    """

    query = serializers.CharField()
    normalized_query = serializers.CharField()
    query_variants = serializers.ListField(child=serializers.CharField())
    strategy = serializers.CharField()
    no_answer = serializers.BooleanField()
    no_answer_reason = serializers.CharField(allow_null=True)
    degraded = serializers.BooleanField()
    warnings = serializers.ListField(child=serializers.CharField())
    context = serializers.CharField()
    citations = RetrievalCitationSerializer(many=True)
    matches = RetrievalMatchSerializer(many=True)
    timings_ms = serializers.DictField()
    counts = serializers.DictField()
    estimated_context_tokens = serializers.IntegerField()
