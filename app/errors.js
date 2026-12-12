'use strict';
/* Shared HTTP-mappable error types. */

class ValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ValidationError';
    this.statusCode = 400;
    this.code = 'invalid_request';
  }
}

class ConflictError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ConflictError';
    this.statusCode = 409;
    this.code = 'conflict';
  }
}

class LimitError extends Error {
  constructor(message) {
    super(message);
    this.name = 'LimitError';
    this.statusCode = 413;
    this.code = 'limit_exceeded';
  }
}

module.exports = { ValidationError, ConflictError, LimitError };
