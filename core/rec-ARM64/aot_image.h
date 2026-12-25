/*
	retro-trainer PLAN RT-132: what the SH4 AOT's files share: the image and the interpreter of its
	misses (aot_arm64.cpp), the finder of a disc's code (aot_disc.cpp), the emit from it
	(aot_emit.cpp), and the check of an image's blocks against that interpreter (aot_check.cpp).
	aot_arm64.h is what the rest of the core sees.
 */
#pragma once
#include "aot_arm64.h"
#ifdef FEAT_SH4_AOT
#include "hw/sh4/dyna/ngen.h"
#include <string>
#include <vector>

#define AOT_CHECK(cond, ...) do { if (!(cond)) { \
		fprintf(stderr, "flycast AOT: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); \
		fflush(stderr); die("flycast AOT check failed"); } } while (0)

namespace aot
{

u32 modeKey(const fpscr_t& f);	// the KEY_MODE bits of f
fpscr_t keyFpscr(u32 key);		// an FPSCR of the mode key names

// A block of an image: its record (aot_arm64.cpp's image format), its bytes in place
struct ImageBlock {
	u32 vaddr, key, size, codeOff, codeLen;
	const u16 *bytes;

	bool serves(u32 mode) const { return key >> (KEY_MODES_SHIFT + mode) & 1; }
	bool fpu() const { return (key & KEY_FPU) != 0; }
};
extern const u8 *imageCode;
extern std::vector<ImageBlock> imageBlocks;	// by vaddr

// A block as the interpreter of an image's misses runs it
struct InterpBlock {
	u32 vaddr, key, size, cycles;
	BlockEndType type;
	std::vector<u16> bytes;
	struct Division { u32 pc, reg[3]; bool isSigned; };
	std::vector<Division> divisions;	// where the decoder folds one (dec_FoldsDivision)
};
bool decode(u32 pc, InterpBlock& e);
DynarecCodeEntryPtr runInterp(InterpBlock& e);
u32 slotNamed(const char *name);
std::vector<void *> importsCopy();	// the table, the image's stubs in it

// aot_disc.cpp: every block the code on the game's disc has, by address, with guest memory left
// holding that code. `log` (may be empty) gets the list.
struct DiscEntry {
	u32 vaddr;
	bool fpu;
};
struct DiscCode {
	std::vector<DiscEntry> entries;
	u32 returnsUncovered;	// return instructions among code that no entry covers
};
DiscCode findDisc(const std::string& log);

// aot_emit.cpp, aot_check.cpp: the work of a mode, then the process's exit
struct EmitTarget { std::string image, log; u32 corrupt; const u8 *coreUuid; };
[[noreturn]] void emitDisc(const EmitTarget& to);
[[noreturn]] void checkImage();
// The meta an image starts with: its header, for `coreUuid` (nullptr: this build)
std::string imageHeader(u32 nblocks, u32 codeSize, const u8 *coreUuid);
std::vector<u8> stubsCode();

}	// namespace aot
#endif
