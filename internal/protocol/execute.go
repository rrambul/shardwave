package protocol

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	executeHeaderSize = 8 + 16 + 1 + 4 + 2
	resultHeaderSize  = 8 + 8
	errorHeaderSize   = 8 + 1
	sessionSize       = 16
	readySize         = 32

	flagUseCache = 1
)

// Execute asks for one forward pass over a stage. On the wire it is
// [u64 id][16 session][u8 flags][u32 pos][u16 len][stage][tensor].
type Execute struct {
	ID       uint64
	Session  [16]byte
	UseCache bool
	Pos      uint32 // tokens already in the session's cache
	Stage    string
	Input    Tensor
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (e *Execute) MarshalBinary() ([]byte, error) {
	if len(e.Stage) > math.MaxUint16 {
		return nil, fmt.Errorf("%w: stage name is %d bytes", ErrMalformed, len(e.Stage))
	}
	b := make([]byte, 0, executeHeaderSize+len(e.Stage)+2+4*len(e.Input.Shape)+len(e.Input.Data))
	b = binary.BigEndian.AppendUint64(b, e.ID)
	b = append(b, e.Session[:]...)
	var flags byte
	if e.UseCache {
		flags |= flagUseCache
	}
	b = append(b, flags)
	b = binary.BigEndian.AppendUint32(b, e.Pos)
	b = binary.BigEndian.AppendUint16(b, uint16(len(e.Stage))) //nolint:gosec // bounded above
	b = append(b, e.Stage...)
	return e.Input.append(b)
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler. Input aliases b. If only
// the stage or the input is malformed, ID is set, so that the peer can be told.
func (e *Execute) UnmarshalBinary(b []byte) error {
	if len(b) < executeHeaderSize {
		return fmt.Errorf("%w: Execute header is truncated", ErrMalformed)
	}
	e.ID = binary.BigEndian.Uint64(b)
	stageLen := int(binary.BigEndian.Uint16(b[29:]))
	rest := b[executeHeaderSize:]
	if len(rest) < stageLen {
		return fmt.Errorf("%w: Execute stage name is truncated", ErrMalformed)
	}
	input, err := parseTensor(rest[stageLen:])
	if err != nil {
		return err
	}
	copy(e.Session[:], b[8:24])
	e.UseCache = b[24]&flagUseCache != 0
	e.Pos = binary.BigEndian.Uint32(b[25:])
	e.Stage = string(rest[:stageLen])
	e.Input = input
	return nil
}

// Result answers an Execute with the same ID. On the wire it is
// [u64 id][u64 compute nanoseconds][tensor].
type Result struct {
	ID           uint64
	ComputeNanos uint64
	Output       Tensor
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (r *Result) MarshalBinary() ([]byte, error) {
	b := make([]byte, 0, resultHeaderSize+2+4*len(r.Output.Shape)+len(r.Output.Data))
	b = binary.BigEndian.AppendUint64(b, r.ID)
	b = binary.BigEndian.AppendUint64(b, r.ComputeNanos)
	return r.Output.append(b)
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler. Output aliases b.
func (r *Result) UnmarshalBinary(b []byte) error {
	if len(b) < resultHeaderSize {
		return fmt.Errorf("%w: Result header is truncated", ErrMalformed)
	}
	out, err := parseTensor(b[resultHeaderSize:])
	if err != nil {
		return err
	}
	r.ID = binary.BigEndian.Uint64(b)
	r.ComputeNanos = binary.BigEndian.Uint64(b[8:])
	r.Output = out
	return nil
}

// ErrorCode classifies an Error so the caller can react to it.
type ErrorCode uint8

// Error codes. Values are part of the wire format.
const (
	CodeInternal     ErrorCode = 1
	CodeUnknownStage ErrorCode = 2
	CodeCacheMiss    ErrorCode = 3
	CodeStageDown    ErrorCode = 4
)

// Error answers an Execute that failed. On the wire it is
// [u64 id][u8 code][UTF-8 message].
type Error struct {
	ID      uint64
	Code    ErrorCode
	Message string
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (e *Error) MarshalBinary() ([]byte, error) {
	b := make([]byte, 0, errorHeaderSize+len(e.Message))
	b = binary.BigEndian.AppendUint64(b, e.ID)
	b = append(b, byte(e.Code))
	return append(b, e.Message...), nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler.
func (e *Error) UnmarshalBinary(b []byte) error {
	if len(b) < errorHeaderSize {
		return fmt.Errorf("%w: Error header is truncated", ErrMalformed)
	}
	e.ID = binary.BigEndian.Uint64(b)
	e.Code = ErrorCode(b[8])
	e.Message = string(b[errorHeaderSize:])
	return nil
}

// Release frees the KV cache of a session. It has no answer.
type Release struct {
	Session [16]byte
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (r *Release) MarshalBinary() ([]byte, error) {
	return append([]byte(nil), r.Session[:]...), nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler.
func (r *Release) UnmarshalBinary(b []byte) error {
	if len(b) != sessionSize {
		return badLength("Release", len(b), sessionSize)
	}
	copy(r.Session[:], b)
	return nil
}

// Ready is the first frame a worker sends to its node, once its stage is
// loaded. Token proves it is the process the node spawned.
type Ready struct {
	Token [32]byte
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (r *Ready) MarshalBinary() ([]byte, error) {
	return append([]byte(nil), r.Token[:]...), nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler.
func (r *Ready) UnmarshalBinary(b []byte) error {
	if len(b) != readySize {
		return badLength("Ready", len(b), readySize)
	}
	copy(r.Token[:], b)
	return nil
}
