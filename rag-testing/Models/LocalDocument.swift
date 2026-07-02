//
//  LocalDocument.swift
//  rag-testing
//
//  Created by I Gusti Ngurah Bagus Ferry Mahayudha on 01/07/26.
//

import Foundation
import SwiftData

@Model
final class LocalDocument {
    @Attribute(.unique) var id: String
    var content: String
    var source: String
    var embedding: [Double] // SwiftData natively knows how to store arrays of doubles
    
    init(id: String, content: String, source: String, embedding: [Double]) {
        self.id = id
        self.content = content
        self.source = source
        self.embedding = embedding
    }
}
