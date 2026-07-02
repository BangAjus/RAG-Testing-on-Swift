//
//  RAGSystem.swift
//  rag-testing
//
//  Created by I Gusti Ngurah Bagus Ferry Mahayudha on 01/07/26.
//

import Foundation
import SwiftData
import FoundationModels
import CoreML
import Embeddings

class RAGSystem {
    private var modelContext: ModelContext
    
    init(modelContext: ModelContext) {
        self.modelContext = modelContext
    }
    
    // MARK: - Core Hybrid Search Execution
    
    func searchRelevantDocuments(for query: String, limit: Int = 3) async -> [LocalDocument] {
        let documents = fetchLocalDocuments()
        guard !documents.isEmpty else { return [] }
        
        // 1. Run Vector Dense Search & Rank Items
        guard let queryEmbedding = await getEmbedding(for: query) else {
            print("⚠️ RAGSystem Warning: Could not generate embedding. Defaulting to keyword search.")
            return Array(runBM25Search(for: query, in: documents).prefix(limit))
        }
        
        let vectorSorted = documents.sorted { doc1, doc2 in
            return cosineSimilarity(queryEmbedding, doc1.embedding) > cosineSimilarity(queryEmbedding, doc2.embedding)
        }
        
        // 2. Run BM25 Sparse Search & Rank Items
        let bm25Sorted = runBM25Search(for: query, in: documents)
        
        // 3. Merge Ranks using Reciprocal Rank Fusion (RRF)
        let rrfScores = reciprocalRankFusion(vectorRanked: vectorSorted, bm25Ranked: bm25Sorted)
        
        // 4. Sort documents by their combined RRF metrics
        let hybridSorted = documents.sorted { doc1, doc2 in
            let score1 = rrfScores[doc1.id] ?? 0.0
            let score2 = rrfScores[doc2.id] ?? 0.0
            return score1 > score2
        }
        
        return Array(hybridSorted.prefix(limit))
    }
    
    // MARK: - BM25 Keyword Engine Logic
    
    private func runBM25Search(for query: String, in documents: [LocalDocument]) -> [LocalDocument] {
        let queryTerms = tokenize(query)
        guard !queryTerms.isEmpty else { return documents }
        
        let totalDocs = Double(documents.count)
        
        // Tokenize documents and build in-memory corpus profiles
        var docTokens: [String: [String]] = [:]
        var totalLength: Double = 0.0
        var documentFrequencies: [String: Double] = [:] // How many docs contain a specific term
        
        for doc in documents {
            let tokens = tokenize(doc.content)
            docTokens[doc.id] = tokens
            totalLength += Double(tokens.count)
            
            // Deduplicate tokens to count unique document frequencies
            for uniqueTerm in Set(tokens) {
                documentFrequencies[uniqueTerm, default: 0.0] += 1.0
            }
        }
        
        let avgdl = totalLength / totalDocs // Average Document Length
        
        // BM25 Constants Hyperparameters
        let k1: Double = 1.5
        let b: Double = 0.75
        
        // Calculate BM25 score dictionary for each document ID
        var scores: [String: Double] = [:]
        
        for doc in documents {
            let tokens = docTokens[doc.id] ?? []
            let docLen = Double(tokens.count)
            var docScore = 0.0
            
            // Count term frequencies inside this specific document
            var termFrequencies: [String: Double] = [:]
            for token in tokens {
                termFrequencies[token, default: 0.0] += 1.0
            }
            
            for term in queryTerms {
                guard let tf = termFrequencies[term], tf > 0 else { continue }
                
                // Calculate Inverse Document Frequency (IDF) with a smoothing factor
                let df = documentFrequencies[term] ?? 0.0
                let idf = log((totalDocs - df + 0.5) / (df + 0.5) + 1.0)
                
                // Classic BM25 math formula iteration step
                let numerator = tf * (k1 + 1.0)
                let denominator = tf + k1 * (1.0 - b + b * (docLen / avgdl))
                
                docScore += idf * (numerator / denominator)
            }
            scores[doc.id] = docScore
        }
        
        // Sort documents descending by computed keyword matches
        return documents.sorted { (scores[$0.id] ?? 0.0) > (scores[$1.id] ?? 0.0) }
    }
    
    // MARK: - Reciprocal Rank Fusion (RRF)
    
    private func reciprocalRankFusion(vectorRanked: [LocalDocument], bm25Ranked: [LocalDocument]) -> [String: Double] {
        var rrfScores: [String: Double] = [:]
        let k: Double = 60.0 // Constant parameter to penalize out-of-bounds low rank jumps
        
        // Process Vector engine ranks
        for (rank, doc) in vectorRanked.enumerated() {
            let rankPlacement = Double(rank + 1)
            rrfScores[doc.id, default: 0.0] += 1.0 / (k + rankPlacement)
        }
        
        // Process BM25 engine ranks
        for (rank, doc) in bm25Ranked.enumerated() {
            let rankPlacement = Double(rank + 1)
            rrfScores[doc.id, default: 0.0] += 1.0 / (k + rankPlacement)
        }
        
        return rrfScores
    }
    
    // MARK: - Text Normalization Tokenizer Helper
    
    private func tokenize(_ text: String) -> [String] {
        // Lowercase, strip punctuation and slice down strings into basic character lists
        let cleanText = text.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted)
        return cleanText.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }
    
    // MARK: - Math Logic Utilities
    
    private func cosineSimilarity(_ v1: [Double], _ v2: [Double]) -> Double {
        guard v1.count == v2.count, !v1.isEmpty else { return 0 }
        let dotProduct = zip(v1, v2).map(*).reduce(0, +)
        let magnitude1 = sqrt(v1.map { $0 * $0 }.reduce(0, +))
        let magnitude2 = sqrt(v2.map { $0 * $0 }.reduce(0, +))
        return dotProduct / (magnitude1 * magnitude2)
    }
    
    private func fetchLocalDocuments() -> [LocalDocument] {
        let descriptor = FetchDescriptor<LocalDocument>()
        return (try? modelContext.fetch(descriptor)) ?? []
    }
    
    /// Generates a native 512-dimension sentence embedding vector completely offline using Apple's OS layer
    private func getEmbedding(for text: String) async -> [Double]? {
        do {
            // 1. Locate the absolute file system path of your blue folder reference resource
            guard let localModelPath = Bundle.main.path(forResource: "all-MiniLM-L6-v2", ofType: nil) else {
                print("❌ RAGSystem Error: 'all-MiniLM-L6-v2' asset folder was not found in the app target bundle.")
                return nil
            }
            
            // 2. Initialize the engine passing the local disk path instead of a web identifier
            let modelBundle = try await Bert.loadModelBundle(from: localModelPath)
            
            // 3. Process vector tokenization weights exactly the same way as before
            let encodedTensor = try modelBundle.encode(text)
            
            let floatScalars = await encodedTensor
                .cast(to: Float.self)
                .shapedArray(of: Float.self)
                .scalars
            
            return floatScalars.map { Double($0) }
            
        } catch {
            print("❌ RAGSystem Built-in Bundle Embedding Failed: \(error.localizedDescription)")
            return nil
        }
    }
    
    /// Generates a local response using modern non-blocking Swift Async/Await syntax
    func generateResponse(for query: String) async throws -> String {
        let relevantDocs = await searchRelevantDocuments(for: query)
        
        // Combine contexts cleanly with line breaks
        let context = relevantDocs.map { $0.content }.joined(separator: "\n\n")
        
        let prompt = """
        Context:
        \(context)
        
        Human: \(query)
        
        Assistant: Based on the given context, I will provide a concise and accurate answer to the question.
        """
        
        return try await callFoundationModel(with: prompt)
    }
    
    /// Natively executes local LLM text generation via the Apple Neural Engine (ANE)
    private func callFoundationModel(with prompt: String) async throws -> String {
        // Instantiates a local session with the device's built-in system language model
        let session = LanguageModelSession()
        
        // Awaits local contextual generation natively without network dependencies
        let response = try await session.respond(to: prompt)
        
        return response.content
    }
}
