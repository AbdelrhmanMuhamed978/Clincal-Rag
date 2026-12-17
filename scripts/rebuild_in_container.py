"""Re-chunk and re-index all documents with new pipeline settings."""
import asyncio
import sys
sys.path.insert(0, '/app')

from pymongo import AsyncMongoClient
from app.services.chunking import chunk_document
from app.services.indexing import index_document
from app.repositories import content
from app.services.inference import InferenceService


async def main():
    workspace_id = '2233ebf77b2a4830bb89f09a3f85cb9e'
    client = AsyncMongoClient('mongodb://root:change-me@mongo:27017/?authSource=admin&directConnection=true')
    db = client.clinical_rag
    
    docs = await db.documents.find({'workspaceId': workspace_id}).to_list(length=100)
    print(f'Found {len(docs)} documents')
    
    for doc in docs:
        doc_id = str(doc['_id'])
        file_name = doc.get('fileName', 'unknown')
        print(f'\n{"="*60}')
        print(f'Processing: {file_name}')
        print(f'{"="*60}')
        
        pages = await content.list_pages(db, workspace_id, doc_id)
        if not pages:
            print('  No pages, skipping')
            continue
        
        print(f'  Pages: {len(pages)}')
        
        # Delete old chunks
        await db.chunks.delete_many({'workspaceId': workspace_id, 'documentId': doc_id})
        print('  Deleted old chunks')
        
        # Re-chunk with new settings
        try:
            chunk_count = await chunk_document(
                db, 
                document=doc, 
                pages=pages, 
                progress=None, 
                plan=None, 
                inference=None
            )
            print(f'  ✓ Created {chunk_count} chunks')
        except Exception as e:
            print(f'  ✗ Chunk failed: {e}')
            import traceback
            traceback.print_exc()
            continue
        
        # Accept all chunks
        await db.chunks.update_many(
            {'workspaceId': workspace_id, 'documentId': doc_id, 'status': 'pending'},
            {'$set': {'status': 'accepted'}}
        )
        print('  ✓ Accepted all chunks')
        
        # Re-index with context headers
        try:
            inference = InferenceService()
            indexed = await index_document(
                db, 
                document=doc, 
                inference=inference, 
                progress=None
            )
            print(f'  ✓ Indexed {indexed} chunks')
        except Exception as e:
            print(f'  ✗ Index failed: {e}')
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    total = await db.chunks.count_documents({'workspaceId': workspace_id})
    indexed = await db.chunks.count_documents({
        'workspaceId': workspace_id, 
        'indexStatus': 'indexed'
    })
    with_header = await db.chunks.count_documents({
        'workspaceId': workspace_id,
        'contextHeader': {'$exists': True, '$ne': ''}
    })
    
    print(f'\n{"="*60}')
    print(f'Summary:')
    print(f'  Total chunks: {total}')
    print(f'  Indexed chunks: {indexed}')
    print(f'  Chunks with context header: {with_header}')
    print(f'{"="*60}')
    
    client.close()


if __name__ == '__main__':
    asyncio.run(main())
