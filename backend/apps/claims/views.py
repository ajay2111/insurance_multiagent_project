from drf_spectacular.utils import OpenApiParameter, extend_schema, extend_schema_view
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from apps.rag.dispatch import schedule_document_ingestion
from apps.rag.errors import InvalidQueryError, RetrievalUnavailableError
from apps.rag.models import DocumentIngestion
from apps.rag.retrieval import RetrievalEngine
from apps.rag.retrieval.serializers import (
    RetrievalRequestSerializer,
    RetrievalResponseSerializer,
    RetrievalUnavailable,
)
from apps.rag.serializers import DocumentIngestionStatusSerializer
from apps.rag.services import purge_document_ingestion
from apps.tenants.models import TenantMembership
from apps.tenants.permissions import TenantRequiredPermission

from .models import Claim, ClaimDocument
from .permissions import ClaimPermission
from .serializers import (
    ClaimDocumentSerializer,
    ClaimDocumentStatusSerializer,
    ClaimDocumentUploadSerializer,
    ClaimSerializer,
    ClaimStatusSerializer,
)
from .services import add_claim_document, create_claim, update_claim_status

TENANT_HEADER_PARAMETER = OpenApiParameter(
    name="X-Tenant-ID",
    type=str,
    location=OpenApiParameter.HEADER,
    required=True,
    description="UUID of the tenant the request is scoped to.",
)

CLAIM_ID_PARAMETER = OpenApiParameter(
    name="id",
    type=int,
    location=OpenApiParameter.PATH,
    description="Numeric ID of the claim.",
)

DOCUMENT_ID_PARAMETER = OpenApiParameter(
    name="document_id",
    type=int,
    location=OpenApiParameter.PATH,
    description="Numeric ID of the claim document.",
)


@extend_schema_view(
    list=extend_schema(parameters=[TENANT_HEADER_PARAMETER]),
    retrieve=extend_schema(parameters=[TENANT_HEADER_PARAMETER, CLAIM_ID_PARAMETER]),
)
class ClaimViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):
    """
    Tenant-scoped claim APIs.

    Only create/list/retrieve plus the explicit ``status`` and ``documents``
    actions are exposed; generic update/destroy are intentionally disabled.
    """

    serializer_class = ClaimSerializer
    permission_classes = [IsAuthenticated, TenantRequiredPermission, ClaimPermission]

    def get_queryset(self):
        # Every query is tenant-scoped; no client-supplied tenant ID is used.
        queryset = Claim.objects.for_tenant(self.request.tenant).select_related(
            "tenant", "customer", "created_by", "updated_by"
        )

        # Customers only ever see their own claims, even inside their tenant.
        if self.request.membership.role == TenantMembership.Role.CUSTOMER:
            queryset = queryset.filter(customer=self.request.user)

        return queryset.order_by("-created_at")

    @extend_schema(
        request=ClaimSerializer,
        responses={200: ClaimSerializer, 201: ClaimSerializer},
        parameters=[TENANT_HEADER_PARAMETER],
    )
    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        claim, created = create_claim(
            tenant=request.tenant,
            user=request.user,
            claim_amount=serializer.validated_data["claim_amount"],
            idempotency_key=serializer.validated_data.get("idempotency_key"),
        )

        output = self.get_serializer(claim)
        return Response(
            output.data,
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )

    @extend_schema(
        request=ClaimStatusSerializer,
        responses={200: ClaimSerializer},
        parameters=[TENANT_HEADER_PARAMETER, CLAIM_ID_PARAMETER],
    )
    @action(detail=True, methods=["patch"], url_path="status")
    def status(self, request, pk=None):
        claim = self.get_object()

        input_serializer = ClaimStatusSerializer(data=request.data)
        input_serializer.is_valid(raise_exception=True)

        claim = update_claim_status(
            claim=claim,
            new_status=input_serializer.validated_data["status"],
            user=request.user,
        )

        return Response(self.get_serializer(claim).data)

    @extend_schema(
        request=ClaimDocumentUploadSerializer,
        responses={
            200: ClaimDocumentSerializer(many=True),
            201: ClaimDocumentSerializer,
        },
        parameters=[TENANT_HEADER_PARAMETER, CLAIM_ID_PARAMETER],
    )
    @action(
        detail=True,
        methods=["get", "post"],
        url_path="documents",
        parser_classes=[MultiPartParser, FormParser],
    )
    def documents(self, request, pk=None):
        claim = self.get_object()

        if request.method == "POST":
            input_serializer = ClaimDocumentUploadSerializer(data=request.data)
            input_serializer.is_valid(raise_exception=True)

            document = add_claim_document(
                claim=claim,
                user=request.user,
                uploaded_file=input_serializer.validated_data["file"],
            )
            return Response(
                ClaimDocumentSerializer(document).data,
                status=status.HTTP_201_CREATED,
            )

        documents = claim.documents.select_related("uploaded_by").order_by(
            "-created_at"
        )
        return Response(ClaimDocumentSerializer(documents, many=True).data)

    @extend_schema(
        responses=ClaimDocumentStatusSerializer,
        parameters=[
            TENANT_HEADER_PARAMETER,
            CLAIM_ID_PARAMETER,
            DOCUMENT_ID_PARAMETER,
        ],
    )
    @action(
        detail=True,
        methods=["get"],
        url_path=r"documents/(?P<document_id>[0-9]+)/status",
    )
    def document_status(self, request, pk=None, document_id=None):
        claim = self.get_object()

        document = claim.documents.filter(pk=document_id).first()
        if document is None:
            raise NotFound("Document not found.")

        return Response(ClaimDocumentStatusSerializer(document).data)

    # GET and DELETE share one URL, so they must share one @action method:
    # the DRF router registers a separate URL pattern per action and the first
    # pattern would otherwise shadow the second, leaving view.action as None.
    @extend_schema(
        methods=["GET"],
        responses=DocumentIngestionStatusSerializer,
        parameters=[
            TENANT_HEADER_PARAMETER,
            CLAIM_ID_PARAMETER,
            DOCUMENT_ID_PARAMETER,
        ],
    )
    @extend_schema(
        methods=["DELETE"],
        responses={204: None},
        parameters=[
            TENANT_HEADER_PARAMETER,
            CLAIM_ID_PARAMETER,
            DOCUMENT_ID_PARAMETER,
        ],
    )
    @action(
        detail=True,
        methods=["get", "delete"],
        url_path=r"documents/(?P<document_id>[0-9]+)/ingestion",
    )
    def document_ingestion(self, request, pk=None, document_id=None):
        """
        Return RAG ingestion status, or purge the document's vectors.

        GET is available to every role that can read the claim; DELETE is
        restricted to tenant admins by ``ClaimPermission``.
        """
        claim = self.get_object()

        document = claim.documents.filter(pk=document_id).first()
        if document is None:
            raise NotFound("Document not found.")

        if request.method == "DELETE":
            purge_document_ingestion(document.id)
            return Response(status=status.HTTP_204_NO_CONTENT)

        ingestion = DocumentIngestion.objects.filter(document=document).first()
        if ingestion is None:
            raise NotFound("Ingestion has not started for this document.")

        return Response(DocumentIngestionStatusSerializer(ingestion).data)

    @extend_schema(
        request=None,
        responses={202: DocumentIngestionStatusSerializer},
        parameters=[
            TENANT_HEADER_PARAMETER,
            CLAIM_ID_PARAMETER,
            DOCUMENT_ID_PARAMETER,
        ],
    )
    @action(
        detail=True,
        methods=["post"],
        url_path=r"documents/(?P<document_id>[0-9]+)/ingestion/reindex",
    )
    def document_ingestion_reindex(self, request, pk=None, document_id=None):
        """Force a safe re-index of an already processed document."""
        claim = self.get_object()

        document = claim.documents.filter(pk=document_id).first()
        if document is None:
            raise NotFound("Document not found.")

        if document.status != ClaimDocument.Status.COMPLETED:
            raise ValidationError(
                {
                    "detail": (
                        "Document must be successfully processed before it can "
                        "be indexed."
                    )
                }
            )

        ingestion = schedule_document_ingestion(document, force=True)
        if ingestion is None:
            raise ValidationError(
                {"detail": "Ingestion could not be scheduled."}
            )

        ingestion.refresh_from_db()
        return Response(
            DocumentIngestionStatusSerializer(ingestion).data,
            status=status.HTTP_202_ACCEPTED,
        )

    @extend_schema(
        request=RetrievalRequestSerializer,
        responses={
            200: RetrievalResponseSerializer,
            503: None,
        },
        parameters=[TENANT_HEADER_PARAMETER, CLAIM_ID_PARAMETER],
    )
    @action(detail=True, methods=["post"], url_path="retrieval/search")
    def retrieval_search(self, request, pk=None):
        """
        Hybrid retrieval over this claim's indexed documents.

        Tenant and claim scope come from the authenticated request and the
        resolved claim object; the body cannot influence either.
        """
        claim = self.get_object()

        input_serializer = RetrievalRequestSerializer(data=request.data)
        input_serializer.is_valid(raise_exception=True)
        data = input_serializer.validated_data

        engine = RetrievalEngine()
        try:
            result = engine.search(
                request.tenant,
                data["query"],
                claim_id=claim.id,
                document_id=data.get("document_id"),
                page_number=data.get("page_number"),
                top_k=data.get("top_k"),
                strategy=data.get("strategy"),
                min_score=data.get("min_score"),
            )
        except RetrievalUnavailableError as exc:
            raise RetrievalUnavailable() from exc
        except InvalidQueryError as exc:
            raise ValidationError({"detail": str(exc)}) from exc

        payload = result.as_dict(snippet_chars=engine.config.snippet_chars)
        payload.pop("tenant_id", None)
        return Response(RetrievalResponseSerializer(payload).data)

