"""Export chunks to JSON for Colab evaluation."""
import asyncio
import json
from pymongo import AsyncMongoClient


async def main():
    workspace_id = '2233ebf77b2a4830bb89f09a3f85cb9e'
    client = AsyncMongoClient('mongodb://root:change-me@mongo:27017/?authSource=admin&directConnection=true')
    db = client.clinical_rag
    
    chunks = await db.chunks.find({
        'workspaceId': workspace_id,
        'status': 'accepted',
    }).to_list(length=1000)
    
    print(f'Found {len(chunks)} chunks')
    
    # Convert to serializable format
    export = []
    for chunk in chunks:
        export.append({
            'chunk_id': str(chunk['_id']),
            'document_id': str(chunk.get('documentId', '')),
            'workspace_id': str(chunk.get('workspaceId', '')),
            'page': chunk.get('page'),
            'section': chunk.get('section', ''),
            'text': chunk.get('text', ''),
            'context_header': chunk.get('contextHeader', ''),
            'semantic': chunk.get('semantic', ''),
            'embedding_text': chunk.get('embeddingText', ''),
            'strength': chunk.get('strength', ''),
            'population': chunk.get('population', ''),
            'society': chunk.get('society', ''),
            'year': chunk.get('year'),
            'status': chunk.get('status', ''),
            'index_status': chunk.get('indexStatus', ''),
        })
    
    with open('/tmp/chunks_export.json', 'w') as f:
        json.dump(export, f, indent=2)
    
    print(f'Exported {len(export)} chunks to /tmp/chunks_export.json')
    
    # Stats
    with_header = sum(1 for c in export if c['context_header'])
    with_semantic = sum(1 for c in export if c['semantic'])
    print(f'  With context header: {with_header}')
    print(f'  With semantic: {with_semantic}')
    
    client.close()


if __name__ == '__main__':
    asyncio.run(main())
