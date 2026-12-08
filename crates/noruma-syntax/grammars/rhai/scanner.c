#include "tree_sitter/parser.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum TokenType { RAW_STRING };

void *tree_sitter_rhai_external_scanner_create(void) { return NULL; }
void tree_sitter_rhai_external_scanner_destroy(void *payload) { (void)payload; }
unsigned tree_sitter_rhai_external_scanner_serialize(void *payload, char *buffer) {
  (void)payload;
  (void)buffer;
  return 0;
}
void tree_sitter_rhai_external_scanner_deserialize(void *payload, const char *buffer, unsigned length) {
  (void)payload;
  (void)buffer;
  (void)length;
}

// Consume the body until a quote followed by the opening number of hashes.
static bool scan_raw_string(TSLexer *lexer, unsigned hashes) {
  while (lexer->lookahead) {
    if (lexer->lookahead != '"') {
      lexer->advance(lexer, false);
      continue;
    }
    lexer->advance(lexer, false);
    unsigned matched = 0;
    while (matched < hashes && lexer->lookahead == '#') {
      matched++;
      lexer->advance(lexer, false);
    }
    if (matched == hashes) {
      lexer->result_symbol = RAW_STRING;
      lexer->mark_end(lexer);
      return true;
    }
  }
  return false;
}

bool tree_sitter_rhai_external_scanner_scan(void *payload, TSLexer *lexer, const bool *valid_symbols) {
  (void)payload;
  if (!valid_symbols[RAW_STRING]) return false;
  while (lexer->lookahead == ' ' || lexer->lookahead == '\t' ||
         lexer->lookahead == '\n' || lexer->lookahead == '\r') {
    lexer->advance(lexer, true);
  }
  if (lexer->lookahead != '#') return false;

  unsigned hashes = 0;
  do {
    hashes++;
    lexer->advance(lexer, false);
  } while (lexer->lookahead == '#');
  if (lexer->lookahead != '"') return false;
  lexer->advance(lexer, false);

  return scan_raw_string(lexer, hashes);
}
