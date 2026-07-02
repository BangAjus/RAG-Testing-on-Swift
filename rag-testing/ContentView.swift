//
//  ContentView.swift
//  rag-testing
//
//  Created by I Gusti Ngurah Bagus Ferry Mahayudha on 01/07/26.
//

import SwiftUI
import SwiftData
import Embeddings

struct ContentView: View {
    @Environment(\.modelContext) private var modelContext
    @Query(sort: \LocalDocument.source) private var storedDocuments: [LocalDocument]
    
    // UI State Variables
    @State private var queryText: String = ""
    @State private var aiResponse: String = ""
    @State private var retrievedChunks: [LocalDocument] = []
    @State private var isProcessing: Bool = false
    
    // NEW: Model asset initialization loading states
    @State private var isModelDownloaded: Bool = false
    @State private var modelLoadingStatus: String = "Initializing model assets..."
    
    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                
                // --- MODEL DOWNLOAD & SEED STATUS MONITOR ---
                VStack(spacing: 4) {
                    HStack {
                        Image(systemName: "circle.fill")
                            .foregroundStyle(storedDocuments.isEmpty ? .red : .green)
                            .font(.caption2)
                        Text("Corpus Status: **\(storedDocuments.count) Documents Seeded**")
                            .font(.caption)
                        Spacer()
                    }
                    
                    HStack {
                        Image(systemName: "cpu")
                            .foregroundStyle(isModelDownloaded ? .blue : .orange)
                            .font(.caption2)
                        Text(isModelDownloaded ? "Embedding Engine: **Ready (On-Device)**" : "Embedding Engine: **\(modelLoadingStatus)**")
                            .font(.caption)
                        Spacer()
                    }
                }
                .padding()
                .background(Color(.systemGroupedBackground))
                
                // --- MAIN TEST PLAYGROUND WORKSPACE ---
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        
                        // Input Fields Panel
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Ask your local Vector Corpus:")
                                .font(.headline)
                            
                            HStack {
                                TextField("e.g., How much is the BCA Xpresi admin fee?", text: $queryText, axis: .vertical)
                                    .textFieldStyle(.roundedBorder)
                                    .lineLimit(1...3)
                                    // Disable input entirely until the model weights are ready in memory
                                    .disabled(isProcessing || !isModelDownloaded)
                                
                                Button(action: executePipelineTest) {
                                    if isProcessing {
                                        ProgressView()
                                            .controlSize(.regular)
                                    } else {
                                        Image(systemName: "paperplane.fill")
                                            .foregroundStyle(.white)
                                            .padding(10)
                                            .background((queryText.isEmpty || !isModelDownloaded || isProcessing) ? Color.gray : Color.blue)
                                            .clipShape(Circle())
                                    }
                                }
                                .disabled(queryText.isEmpty || isProcessing || !isModelDownloaded)
                            }
                        }
                        .padding()
                        .background(Color(.secondarySystemGroupedBackground))
                        .cornerRadius(12)
                        
                        // --- INTERACTION OUTPUT SECTION ---
                        if !aiResponse.isEmpty || !retrievedChunks.isEmpty {
                            
                            // 1. The Final Answer Box
                            VStack(alignment: .leading, spacing: 10) {
                                Text("🤖 Local Foundation Model Output")
                                    .font(.subheadline)
                                    .fontWeight(.bold)
                                    .foregroundStyle(.blue)
                                
                                Text(aiResponse)
                                    .font(.body)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .padding()
                            .background(Color.blue.opacity(0.08))
                            .cornerRadius(12)
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(Color.blue.opacity(0.2), lineWidth: 1)
                            )
                            
                            // 2. RAG Diagnostic Chunk Viewer
                            VStack(alignment: .leading, spacing: 10) {
                                Text("🔍 Semantic Retrieval Diagnostics (Top Chunks)")
                                    .font(.subheadline)
                                    .fontWeight(.bold)
                                    .foregroundStyle(.secondary)
                                
                                ForEach(retrievedChunks) { doc in
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack {
                                            Image(systemName: "doc.text.fill")
                                                .font(.caption)
                                            Text(doc.source)
                                                .font(.caption)
                                                .fontWeight(.bold)
                                            Spacer()
                                            Text("ID: \(doc.id)")
                                                .font(.system(.caption2, design: .monospaced))
                                        }
                                        .foregroundStyle(.secondary)
                                        
                                        Text(doc.content)
                                            .font(.footnote)
                                            .padding(8)
                                            .background(Color(.systemGray6))
                                            .cornerRadius(6)
                                    }
                                    .padding(.bottom, 4)
                                }
                            }
                            .padding()
                            .background(Color(.secondarySystemGroupedBackground))
                            .cornerRadius(12)
                        }
                    }
                    .padding()
                }
            }
            .navigationTitle("RAG Diagnostic Hub")
            .background(Color(.systemGroupedBackground).edgesIgnoringSafeArea(.bottom))
            // NEW: Warm up the embedding engine on background threads as soon as view loads
            .task {
                await warmUpEmbeddingEngine()
            }
        }
    }
    
    // MARK: - Orchestration Logic
    
    /// Pre-loads or streams the required Hugging Face assets straight to device sandbox memory on boot
    private func warmUpEmbeddingEngine() async {
        guard !isModelDownloaded else { return }
        
        // Temporarily change status message if file fetch takes time
        withAnimation {
            modelLoadingStatus = "Downloading model weights (~45MB)..."
        }
        
        do {
            // Instantiate an instance dummy call to fire the local caching system
            let _ = try await Embeddings.Bert.loadModelBundle(from: "sentence-transformers/all-MiniLM-L6-v2")
            
            // Once loaded successfully, update our indicator flags
            await MainActor.run {
                withAnimation {
                    self.isModelDownloaded = true
                }
            }
        } catch {
            await MainActor.run {
                self.modelLoadingStatus = "Download Failed: Check your Internet Connection."
                print("❌ Cold start download error: \(error.localizedDescription)")
            }
        }
    }
    
    private func executePipelineTest() {
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        
        isProcessing = true
        aiResponse = ""
        retrievedChunks = []
        
        Task {
            let ragSystem = RAGSystem(modelContext: modelContext)
            let chunks = await ragSystem.searchRelevantDocuments(for: queryText)
            
            await MainActor.run {
                self.retrievedChunks = chunks
            }
            
            do {
                let completeAnswer = try await ragSystem.generateResponse(for: queryText)
                await MainActor.run {
                    self.aiResponse = completeAnswer
                    self.isProcessing = false
                }
            } catch {
                await MainActor.run {
                    self.aiResponse = "Execution Error: \(error.localizedDescription)"
                    self.isProcessing = false
                }
            }
        }
    }
}
