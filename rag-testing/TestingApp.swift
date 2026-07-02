//
//  rag_testingApp.swift
//  rag-testing
//
//  Created by I Gusti Ngurah Bagus Ferry Mahayudha on 01/07/26.
//

import SwiftUI
import SwiftData

@main
struct TestingApp: App {
    let container: ModelContainer
        
    init() {
        do {
            container = try ModelContainer(for: LocalDocument.self)
            try seedDatabaseIfNeeded(context: container.mainContext)
        } catch {
            fatalError("Failed to configure SwiftData Container: \(error)")
        }
    }
    
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
        .modelContainer(container)
    }
    
    private func seedDatabaseIfNeeded(context: ModelContext) throws {
        let descriptor = FetchDescriptor<LocalDocument>()
        let existingCount = try context.fetchCount(descriptor)
        guard existingCount == 0 else { return }
        
        print("SwiftData is empty. Fetching data from Python DB dump...")
        
        let rawReader = LegacySQLiteReader()
        let rawDocs = rawReader.extractAllRowsFromBundle() // Fetches text-only models now
        
        // Insert records into SwiftData
        for doc in rawDocs {
            
            let swiftDataDoc = LocalDocument(
                id: doc.id,
                content: doc.content,
                source: doc.source,
                embedding: doc.embedding // Saves a true 512-dimensional vector array directly
            )
            context.insert(swiftDataDoc)
        }
        
        try context.save()
        print("Successfully seeded SwiftData with \(rawDocs.count) rows using native NLEmbeddings.")
    }
}
