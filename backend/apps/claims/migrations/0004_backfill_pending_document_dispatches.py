from django.db import migrations


def backfill_pending_dispatches(apps, schema_editor):
    """
    Create outbox rows for documents that were uploaded before Phase 6.

    They stay PENDING until the next sweeper run, which publishes them.
    """
    ClaimDocument = apps.get_model("claims", "ClaimDocument")
    DocumentProcessingDispatch = apps.get_model(
        "claims", "DocumentProcessingDispatch"
    )

    pending_ids = ClaimDocument.objects.filter(
        status="PENDING"
    ).values_list("pk", flat=True)

    DocumentProcessingDispatch.objects.bulk_create(
        [
            DocumentProcessingDispatch(document_id=document_id)
            for document_id in pending_ids
        ],
        ignore_conflicts=True,
    )


def remove_dispatches(apps, schema_editor):
    # Outbox rows are generated bookkeeping and may include rows created after
    # this migration, so reverse is intentionally a no-op.
    pass


class Migration(migrations.Migration):

    dependencies = [
        ("claims", "0003_claimdocumentpage_documentprocessingdispatch_and_more"),
    ]

    operations = [
        migrations.RunPython(backfill_pending_dispatches, remove_dispatches),
    ]
