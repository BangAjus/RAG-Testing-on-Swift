//
//  LegacySQLWritter.swift
//  rag-testing
//
//  Created by I Gusti Ngurah Bagus Ferry Mahayudha on 01/07/26.
//

import Foundation
import SQLite3

/// An intermediate storage structure to hold data safely during translation from SQLite to SwiftData
struct RawDocument {
    let id: String
    let content: String
    let source: String
    let embedding: [Double]
}

final class LegacySQLiteReader {
    private var dbPointer: OpaquePointer?
    
    /// Scans the app bundle file, opens a secure connection, and extracts all rows.
    func extractAllRowsFromBundle() -> [RawDocument] {
        var extractedDocuments: [RawDocument] = []
        
        // 1. Locate the KnowledgeBase.db asset packed inside your Xcode target bundle
        guard let dbPath = Bundle.main.path(forResource: "KnowledgeBase", ofType: "db") else {
            print("❌ LegacySQLiteReader Error: KnowledgeBase.db was not found in the main application bundle.")
            return []
        }
        
        // 2. Open connection using safe read-only configuration flags
        if sqlite3_open_v2(dbPath, &dbPointer, SQLITE_OPEN_READONLY, nil) != SQLITE_OK {
            print("❌ LegacySQLiteReader Error: Unable to open database link context.")
            return []
        }
        
        // Assures that memory pointers drop safely when the main routine block closes execution
        defer {
            if sqlite3_close(dbPointer) != SQLITE_OK {
                print("⚠️ LegacySQLiteReader Warning: Failed to cleanly drop active database connections.")
            }
        }
        
        // 3. Prepare the raw SQL query string matching your Python column layout
        let query = "SELECT id, content, source, embedding FROM documents;"
        var statement: OpaquePointer?
        
        if sqlite3_prepare_v2(dbPointer, query, -1, &statement, nil) == SQLITE_OK {
            
            // 4. Iterate over every database row matching the extraction criteria
            while sqlite3_step(statement) == SQLITE_ROW {
                
                // Read text pointers safely checking C-level compatibility
                guard let idCString = sqlite3_column_text(statement, 0),
                      let contentCString = sqlite3_column_text(statement, 1),
                      let sourceCString = sqlite3_column_text(statement, 2) else {
                    continue
                }
                
                let id = String(cString: idCString)
                let content = String(cString: contentCString)
                let source = String(cString: sourceCString)
                
                // 5. Unpack raw vector binary blob payload
                if let blobPointer = sqlite3_column_blob(statement, 3) {
                    let blobLength = Int(sqlite3_column_bytes(statement, 3))
                    let rawBlobData = Data(bytes: blobPointer, count: blobLength)
                    
                    // Call out to translate float32 buffer to double dimensions
                    let embeddingVector = unpackEmbedding(from: rawBlobData)
                    
                    let documentRecord = RawDocument(
                        id: id,
                        content: content,
                        source: source,
                        embedding: embeddingVector
                    )
                    extractedDocuments.append(documentRecord)
                }
            }
        } else {
            let errorMsg = String(cString: sqlite3_errmsg(dbPointer))
            print("❌ LegacySQLiteReader Error: SQL Prepare statement failed. Reason: \(errorMsg)")
        }
        
        // Wipe local query tracker allocations out of the compilation register
        sqlite3_finalize(statement)
        return extractedDocuments
    }
    
    /// Decodes the byte stream coming out of the Python database into native numerical types.
    private func unpackEmbedding(from data: Data) -> [Double] {
        // Since Python's numpy array outputs .astype('float32'), each item occupies exactly 4 bytes
        let elementCount = data.count / MemoryLayout<Float>.size
        var floatArray = [Float](repeating: 0.0, count: elementCount)
        
        // Safely extract raw byte segments into the contiguous float buffer space
        _ = floatArray.withUnsafeMutableBytes { buffer in
            data.copyBytes(to: buffer)
        }
        
        // Convert the Float32 array layout elements directly to Float64 (Double) to keep math consistent
        return floatArray.map { Double($0) }
    }
}
