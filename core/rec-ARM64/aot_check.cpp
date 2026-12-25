/*
	retro-trainer PLAN RT-132: the mode Check (aot_arm64.cpp's header; the Mac's tooling): every block
	of an image, in every FPSCR mode it serves, against the interpreter that runs an image's misses
	(runInterp), each from the same made-up registers and memory. It is the only check of code nobody
	has played. What must agree, to the bit: every register, the memory written, each access to anything
	that is not RAM (its order, address, size and value), the cycle counter, the next address, and
	whether the block went on to the next one or stopped.

	A trial. RAM holds the image's blocks where the game has them and, everywhere else, words that are
	mostly pointers into the largest stretch without a block, so what follows a pointer stays clear of
	the code. The registers, and the constants the block loads off its pc, are drawn from
	the trial's seed, FPSCR's mode bits being the block's. A side
	runs from the image's mainloop: the first miss starts it and the second ends it, so its entry, its
	time-slice check and its exit are the ones a run has. The image's side has an import table of its
	own, whose memory functions, BIOS trap and miss are the ones here; the interpreter's handlers reach
	the same functions through the core's pointers. RAM is really read and written; what is not RAM
	reads as a function of the address and the count of accesses, and no device is touched. In some
	trials an interrupt waits, which SR may let in.

	The compiler writes RAM at a constant address itself, unseen by those functions, so what the image
	wrote is compared where either side is known to have written, and all of RAM against its first
	contents every SweepEvery trials. A sweep that finds a difference runs its trials again one by one.

	Left out, counted: a trial in which the interpreter writes the block's own bytes, which the compiled
	block has by then read; another is drawn. An op of `unfinished`, on which the core ends the process
	on either side, is seen as an access and gone on from. Not compared: the compiler's two scratch
	members of the context (jdyn, temp_reg), and, where both sides end in the core's fatal exception,
	anything but its words. Not proved, both sides having it from one place: a block's extent and cycles
	(the decoder's), an op the compiler leaves to the interpreter's handler, and a folded division, which
	runInterp folds as the compiler does.
 */
#include "types.h"
#include "aot_image.h"
#if defined(FEAT_SH4_AOT) && !defined(TARGET_IPHONE)
#include "hw/sh4/dyna/blockmanager.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/sh4_interrupts.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/sh4_mmr.h"
#include "hw/sh4/sh4_opcode_list.h"
#include "reios/reios.h"

#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

namespace aot
{
namespace
{

constexpr u32 Trials = 64;		// a block in a mode; chosen
constexpr u32 MostDraws = 64;	// for one trial, before the block is said not to run
constexpr u32 SweepEvery = 4096;
constexpr u32 MostNamed = 200;

struct Random
{
	u64 state;
	u32 operator()()
	{
		// splitmix64
		u64 z = state += 0x9e3779b97f4a7c15ULL;
		z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ULL;
		z = (z ^ z >> 27) * 0x94d049bb133111ebULL;
		return (u32)(z >> 32);
	}
	u32 below(u32 n) { return (*this)() % n; }
};

struct Access	// to what is not RAM
{
	u32 addr;
	u8 size;
	char kind;	// r, w; q: a store queue's flush; t: a BIOS trap; u: an op of `unfinished`
	u64 value;
	bool operator==(const Access& o) const { return addr == o.addr && size == o.size && kind == o.kind && value == o.value; }
};
struct Write { u32 at, size; };	// in RAM, by offset

enum End { NextBlock, Stopped, CheckFailed, Fatal, Raised };
const char *const EndName[] = { "the next block", "a stop", "its own check failing", "a fatal exception", "an SH4 exception nobody caught" };

struct Side
{
	Sh4Context ctx;
	std::vector<Access> device;
	std::vector<Write> writes;
	u32 next;		// where the next block was asked for; ctx.pc is what the block stored
	std::array<u32, 3> events;	// CCN's EXPEVT, INTEVT and TRA
	End end;
	std::string fatal;
};
struct Start
{
	Sh4Context ctx;
	bool stop;		// the emulator is stopped as the block starts, for its time-slice check and its exit to see
	bool interrupt;	// one waits
	// the block never runs: its time-slice check sees the stop
	bool atCheck() const { return stop && ctx.cycle_counter < 0; }
};

std::vector<u8> firstRam;
u32 scratch, scratchSize;	// offsets in RAM
std::vector<void *> table;

// The side running now
Side *side;
bool entered, stopEarly;
DynarecCodeEntryPtr imageEntry;	// null: the interpreter's side
InterpBlock *interpEntry;

/**** memory ****/

template<typename T>
T readAny(u32 addr)
{
	T v;
	if (const u8 *p = GetMemPtr(addr, sizeof(T)))
	{
		memcpy(&v, p, sizeof v);
		return v;
	}
	Random r{ (u64)addr << 32 | side->device.size() };
	v = (T)(r() | (u64)r() << 32);
	side->device.push_back({ addr, sizeof(T), 'r', (u64)v });
	return v;
}
template<typename T>
void writeAny(u32 addr, T v)
{
	if (u8 *p = GetMemPtr(addr, sizeof(T)))
	{
		side->writes.push_back({ (u32)(p - &mem_b[0]), sizeof(T) });
		memcpy(p, &v, sizeof v);
	}
	else
		side->device.push_back({ addr, sizeof(T), 'w', (u64)v });
}
template<typename T> T DYNACALL checkRead(u32 addr) { return readAny<T>(addr); }
s32 DYNACALL checkRead8s(u32 addr) { return (s8)readAny<u8>(addr); }
s32 DYNACALL checkRead16s(u32 addr) { return (s16)readAny<u16>(addr); }
template<typename T> void DYNACALL checkWrite(u32 addr, T v) { writeAny<T>(addr, v); }
void DYNACALL checkSqWrite(u32 addr, Sh4Context *) { side->device.push_back({ addr, 32, 'q', 0 }); }
// What the core's handlers, which the compiled block calls too, end the process on: seen as an access
// and gone on from
struct Unfinished { u16 op, mask; bool (*when)(const Sh4Context&); OpCallFP *core; };
Unfinished unfinished[] = {
	{ 0xf0ed, 0xf0ff, [](const Sh4Context& c) { return c.fpscr.PR == 1; }, nullptr },	// fipr FVm,FVn
	{ 0x000f, 0xf00f, [](const Sh4Context& c) { return c.sr.S == 1; }, nullptr },	// mac.l @Rm+,@Rn+
	{ 0x400f, 0xf00f, [](const Sh4Context& c) { return c.sr.S == 1; }, nullptr },	// mac.w @Rm+,@Rn+
};
void DYNACALL checkUnfinished(Sh4Context *ctx, u32 op)
{
	const Unfinished& u = *std::find_if(std::begin(unfinished), std::end(unfinished), [op](const Unfinished& x) { return (op & x.mask) == x.op; });
	if (u.when(*ctx))
		side->device.push_back({ 0, 2, 'u', op });
	else
		u.core(ctx, op);
}
void DYNACALL checkTrap(Sh4Context *ctx, u32 op)
{
	side->device.push_back({ ctx->pc, 2, 't', op });
	ctx->pc = ctx->pr;	// where the BIOS's functions return
}

/**** a side ****/

DynarecCodeEntryPtr DYNACALL checkMiss(u32 pc)
{
	if (!entered)
	{
		Sh4cntx.pc = pc;
		entered = true;
		if (stopEarly)
			Sh4cntx.CpuRunning = 0;
		return imageEntry != nullptr ? imageEntry : runInterp(*interpEntry);
	}
	side->end = NextBlock;
	side->next = pc;
	return (DynarecCodeEntryPtr)stub(StubEndMainloop);
}
DynarecCodeEntryPtr DYNACALL checkFail(u32)
{
	side->end = CheckFailed;
	return (DynarecCodeEntryPtr)stub(StubEndMainloop);
}

void runSide(Side& s, const Start& start, DynarecCodeEntryPtr image, InterpBlock& interp)
{
	side = &s;
	s.device.clear();
	s.writes.clear();
	s.fatal.clear();
	s.end = Stopped;
	s.next = 0;
	entered = false;
	stopEarly = start.stop;
	imageEntry = image;
	interpEntry = &interp;
	CCN_EXPEVT = CCN_INTEVT = CCN_TRA = 0;
	Sh4cntx = start.ctx;
	InterruptPend(sh4_IRL_9, start.interrupt);
	SRdecode();
	Sh4cntx.restoreHostRoundingMode();
	try {
		((void (*)(void *, void **))stub(StubMainloop))((u8 *)&Sh4cntx + sizeof(Sh4Context), table.data());
	} catch (const FlycastException& ex) {
		s.end = Fatal;
		s.fatal = ex.what();
	} catch (const SH4ThrownException&) {
		s.end = Raised;
	}
	setDefaultRoundingMode();
	s.ctx = Sh4cntx;
	s.events = { CCN_EXPEVT, CCN_INTEVT, CCN_TRA };
}

/**** what a trial starts from ****/

u32 pointer(Random& r)
{
	constexpr u32 Mirror[] = { 0x8c000000, 0x8c000000, 0x8c000000, 0xac000000, 0x0c000000 };
	const u32 align = r.below(16) ? 7 : r.below(4);	// a few unaligned, which the core allows
	return Mirror[r.below(std::size(Mirror))] + scratch + 0x1000 + (r.below(scratchSize - 0x2000) & ~align);
}

u32 anyFloat(Random& r)
{
	constexpr float Floats[] = { 0.f, -0.f, 1.f, -1.f, 0.5f, 3.14159265f, -250.25f, 1e6f, 1e-4f, 2147483520.f, 2147483648.f, -2147483648.f, 65535.f };
	constexpr u32 Rare[] = { 0x7f800000, 0xff800000, 0x7fc00000, 0x7fbfffff, 0xffc12345, 0x00000001, 0x807fffff, 0x00800000 };
	u32 v;
	switch (r.below(8))
	{
	case 0: return r();
	case 1: return Rare[r.below(std::size(Rare))];
	case 2:
	case 3:
		{
			const float f = ((s32)r() >> r.below(24)) * 0.0078125f;
			memcpy(&v, &f, 4);
			return v;
		}
	default:
		memcpy(&v, &Floats[r.below(std::size(Floats))], 4);
		return v;
	}
}

u32 anyWord(Random& r)
{
	switch (r.below(16))
	{
	case 0: return r();
	case 1: return 0;
	case 2:
	case 3: return r.below(256);
	case 4: return -r.below(256);
	case 5: return anyFloat(r);
	case 6:	// a store queue, a device
		return (r.below(2) ? 0xe0000000 : 0xa05f0000) + (r.below(0x4000) & ~3);
	default: return pointer(r);
	}
}

Sh4Context drawStart(Random& r, const ImageBlock& b, u32 mode)
{
	Sh4Context c;
	memset(&c, 0, sizeof c);
	for (SQBuffer& q : c.sq_buffer)
		for (size_t i = 0; i < sizeof q; i += 4)
		{
			const u32 v = r();
			memcpy((u8 *)&q + i, &v, 4);
		}
	for (int i = 0; i < 16; i++)
	{
		const u32 x = anyFloat(r), f = anyFloat(r);
		memcpy(&c.xf[i], &x, 4);
		memcpy(&c.fr[i], &f, 4);
		c.r[i] = i > 0 && r.below(6) == 0 ? c.r[r.below(i)] : anyWord(r);
	}
	// what a draw seldom gives and the block tells apart: a compare's equal, a loop's last turn, a store
	// queue for `pref`
	for (u32 i = 0; i < b.size / 2; i++)
	{
		const u16 op = b.bytes[i];
		u32 &rn = c.r[op >> 8 & 15], &rm = c.r[op >> 4 & 15];
		if (r.below(4))
			continue;
		if ((op & 0xff00) == 0x8800)		// cmp/eq #imm,R0
			c.r[0] = (s32)(s8)op;
		else if ((op & 0xf00f) == 0x3000)	// cmp/eq Rm,Rn
			rn = rm;
		else if ((op & 0xf00f) == 0x2008)	// tst Rm,Rn
			rn = 0;
		else if ((op & 0xf0ff) == 0x4010)	// dt Rn
			rn = 1;
		else if ((op & 0xf0ff) == 0x0083)	// pref @Rn
			rn = 0xe0000000 + (r() & 0x03fffffc);
	}
	c.mac.l = anyWord(r);
	c.mac.h = anyWord(r);
	for (u32& v : c.r_bank)
		v = anyWord(r);
	c.gbr = pointer(r);
	c.ssr = r() & 0x700083f3;
	c.spc = pointer(r) & ~1;
	c.sgr = anyWord(r);
	c.dbr = pointer(r);
	c.vbr = pointer(r) & ~0xff;
	c.pr = pointer(r) & ~1;
	c.fpul = r.below(2) ? anyWord(r) : anyFloat(r);
	c.pc = b.vaddr;
	c.jdyn = r();
	c.temp_reg = r();
	c.sr.setFull(r() & ~(r.below(8) ? 0x10000000 : 0));	// BL seldom: an exception under it is fatal
	c.old_sr.status = c.sr.status;
	c.old_sr.RB &= c.sr.MD;
	c.fpscr.full = r() & 0x003fffff;
	const fpscr_t m = keyFpscr(mode);
	c.fpscr.PR = m.PR;
	c.fpscr.SZ = m.SZ;
	c.fpscr.RM = m.RM == 1 ? 1 : r.below(8) ? 0 : 2 + r.below(2);	// every other value rounds to nearest
	c.old_fpscr = c.fpscr;
	c.CpuRunning = 1;
	c.sh4_sched_next = 1 << 30;	// no event of the scheduler's falls in a trial
	c.cycle_counter = r.below(4) ? r.below(SH4_TIMESLICE) : r.below(2) ? 0 : -(int)r.below(SH4_TIMESLICE);
	c.doSqWrite = &checkSqWrite;
	return c;
}

/**** a trial ****/

struct Count
{
	u64 trials, redrawn, unfinished, interrupted, differ, taken[std::size(EndName)], slices;
	std::map<std::string, u64> kinds;
};
Count n;
std::set<u32> named;	// the addresses of blocks that differed
Side interpSide, imageSide;

void restore(const Side& s)
{
	for (const Write& w : s.writes)
		memcpy(&mem_b[w.at], &firstRam[w.at], w.size);
}

std::string hex(u64 v)
{
	char s[24];
	snprintf(s, sizeof s, "%llx", (unsigned long long)v);
	return s;
}

std::string say(const Side& s, size_t i)
{
	if (i >= s.device.size())
		return "nothing";
	const Access& a = s.device[i];
	return std::string(1, a.kind) + std::to_string(a.size) + " " + hex(a.addr) + "=" + hex(a.value);
}

// The first way the image's side parted from the interpreter's, as `kind: detail`; empty when it did not.
// `wrote` is what the interpreter's side left in the RAM it wrote, in its writes' order.
std::string firstDifference(const std::vector<u8>& wrote)
{
	const Side &a = imageSide, &b = interpSide;
	if (a.end != b.end || a.fatal != b.fatal)
		return std::string("end: the image's was ") + EndName[a.end] + " " + a.fatal + ", the interpreter's " + EndName[b.end] + " " + b.fatal;
	if (a.end == Fatal)
		return "";
	if (a.ctx.pc != b.ctx.pc || a.next != b.next)
		return "next address: " + hex(a.next) + ", pc " + hex(a.ctx.pc) + ", the interpreter's " + hex(b.next) + ", pc " + hex(b.ctx.pc);
	if (a.ctx.cycle_counter != b.ctx.cycle_counter)
		return "cycles: the counter is " + std::to_string(a.ctx.cycle_counter) + ", the interpreter's " + std::to_string(b.ctx.cycle_counter);
	for (size_t i = 0; i < std::max(a.device.size(), b.device.size()); i++)
		if (i >= a.device.size() || i >= b.device.size() || !(a.device[i] == b.device[i]))
			return "device: access " + std::to_string(i) + " is " + say(a, i) + ", the interpreter's " + say(b, i);
	// RAM where the interpreter wrote, then where the image did and it did not
	size_t k = 0;
	for (const Write& w : b.writes)
	{
		if (memcmp(&mem_b[w.at], &wrote[k], w.size))
			return "memory: " + std::to_string(w.size) + " bytes at " + hex(0x8c000000 + w.at) + " differ";
		k += w.size;
	}
	for (const Write& w : a.writes)
		for (u32 i = w.at; i < w.at + w.size; i++)
			if (mem_b[i] != firstRam[i]
					&& std::none_of(b.writes.begin(), b.writes.end(), [i](const Write& o) { return i >= o.at && i < o.at + o.size; }))
				return "memory: the image wrote at " + hex(0x8c000000 + i) + ", the interpreter did not";
	Sh4Context x = a.ctx, y = b.ctx;
	x.jdyn = y.jdyn = x.temp_reg = y.temp_reg = 0;
	for (size_t i = 0; i < sizeof x; i += 4)
	{
		u32 u, v;
		memcpy(&u, (const u8 *)&x + i, 4);
		memcpy(&v, (const u8 *)&y + i, 4);
		if (u != v)
		{
			auto in = [i](size_t from, size_t size) { return i >= from && i < from + size; };
#define CHECK_NAME(m) if (in(offsetof(Sh4Context, m), sizeof x.m)) \
				return "register: " #m "[" + std::to_string((i - offsetof(Sh4Context, m)) / 4) + "] is " + hex(u) + ", the interpreter's " + hex(v);
			CHECK_NAME(xf) CHECK_NAME(fr) CHECK_NAME(r) CHECK_NAME(mac) CHECK_NAME(r_bank) CHECK_NAME(gbr) CHECK_NAME(ssr)
			CHECK_NAME(spc) CHECK_NAME(sgr) CHECK_NAME(dbr) CHECK_NAME(vbr) CHECK_NAME(pr) CHECK_NAME(fpul) CHECK_NAME(sr)
			CHECK_NAME(fpscr) CHECK_NAME(old_sr) CHECK_NAME(old_fpscr)
#undef CHECK_NAME
			return "register: context byte " + std::to_string(i) + " is " + hex(u) + ", the interpreter's " + hex(v);
		}
	}
	if (a.events != b.events)
		return "register: CCN EXPEVT, INTEVT, TRA are " + hex(a.events[0]) + " " + hex(a.events[1]) + " " + hex(a.events[2]);
	return "";
}

// The constants a block loads off its pc, drawn for the trial (in RAM and in its first contents alike)
// and put back at its end: a literal is otherwise one value in every trial
class Literals
{
public:
	Literals(Random& r, const ImageBlock& b)
	{
		for (u32 i = 0; i < b.size / 2; i++)
		{
			const u16 op = b.bytes[i];
			const u32 a = ((b.vaddr + 2 * i + 4) & ~3) + 4 * (op & 0xff);	// mov.l @(disp,PC),Rn
			if ((op & 0xf000) != 0xd000 || (a < b.vaddr + b.size && a + 4 > b.vaddr) || GetMemPtr(a, 4) == nullptr || r.below(4) == 0)
				continue;
			const u32 at = a & RAM_MASK;
			u32 was;
			memcpy(&was, &firstRam[at], 4);
			kept.push_back({ at, was });
			put(at, anyWord(r));
		}
	}
	~Literals()
	{
		for (size_t i = kept.size(); i-- > 0;)
			put(kept[i].first, kept[i].second);
	}

private:
	static void put(u32 at, u32 v)
	{
		memcpy(&firstRam[at], &v, 4);
		memcpy(&mem_b[at], &v, 4);
	}
	std::vector<std::pair<u32, u32>> kept;
};

struct Trial { u32 block, mode, t; };
bool atCheck;	// the last trial's Start::atCheck

// False when no draw could be run; `why` is the difference, if any
bool runTrial(const Trial& at, InterpBlock& interp, std::string& why)
{
	const ImageBlock& b = imageBlocks[at.block];
	const u32 own = b.vaddr & RAM_MASK;
	std::vector<u8> wrote;
	for (u32 draw = 0; draw < MostDraws; draw++)
	{
		Random r{ (u64)b.vaddr << 32 | at.mode << 24 | at.t << 8 | draw };
		Start start{ drawStart(r, b, at.mode) };
		const Literals literals(r, b);
		start.stop = r.below(8) == 0;
		start.interrupt = r.below(4) == 0;
		atCheck = start.atCheck();
		runSide(interpSide, start, nullptr, interp);
		wrote.clear();
		bool ownBytes = false;
		for (const Write& w : interpSide.writes)
		{
			wrote.insert(wrote.end(), &mem_b[w.at], &mem_b[w.at] + w.size);
			ownBytes = ownBytes || (w.at < own + b.size && w.at + w.size > own);
		}
		restore(interpSide);
		if (ownBytes)
		{
			n.redrawn++;
			continue;
		}
		runSide(imageSide, start, (DynarecCodeEntryPtr)(imageCode + b.codeOff), interp);
		why = firstDifference(wrote);
		restore(imageSide);
		restore(interpSide);	// a constant address the image wrote itself, as the interpreter did
		n.trials++;
		n.taken[interpSide.end]++;
		n.slices += start.ctx.cycle_counter < 0;
		n.interrupted += interpSide.events[1] != 0;
		n.unfinished += std::any_of(interpSide.device.begin(), interpSide.device.end(), [](const Access& a) { return a.kind == 'u'; });
		return true;
	}
	return false;
}

// Said once an address, the first MostNamed of them
void differs(const Trial& t, const std::string& why)
{
	n.kinds[why.substr(0, why.find(':'))]++;
	n.differ++;
	if (named.insert(imageBlocks[t.block].vaddr).second && named.size() <= MostNamed)
		fprintf(stderr, "flycast AOT check: %08x mode %x trial %u: %s\n", imageBlocks[t.block].vaddr, t.mode, t.t, why.c_str());
}

bool ramIsFirst()
{
	return !memcmp(&mem_b[0], firstRam.data(), RAM_SIZE);
}

// A block wrote RAM where the interpreter did not and no function here saw it: which
void findStray(const std::vector<Trial>& batch)
{
	memcpy(&mem_b[0], firstRam.data(), RAM_SIZE);
	u32 found = 0;
	for (const Trial& t : batch)
	{
		InterpBlock e;
		std::string why;
		Sh4cntx.fpscr = keyFpscr(t.mode);
		Sh4cntx.sr.FD = 0;
		decode(imageBlocks[t.block].vaddr, e);
		const Count keep = n;
		runTrial(t, e, why);
		n = keep;
		if (ramIsFirst())
			continue;
		u32 i = 0;
		while (mem_b[i] == firstRam[i])
			i++;
		differs(t, "stray write: at " + hex(0x8c000000 + i) + ", which the interpreter did not write");
		found++;
		memcpy(&mem_b[0], firstRam.data(), RAM_SIZE);
	}
	if (found == 0)
	{
		n.differ++;
		n.kinds["stray write"]++;
		fprintf(stderr, "flycast AOT check: RAM changed in a batch of trials, and in none of them run again\n");
	}
}

void prepare()
{
	// RAM: the blocks, and words around them
	std::vector<bool> code(RAM_SIZE / 0x1000);
	for (const ImageBlock& b : imageBlocks)
		if (GetMemPtr(b.vaddr, b.size) != nullptr)
			for (u32 p = (b.vaddr & RAM_MASK) / 0x1000; p <= ((b.vaddr & RAM_MASK) + b.size - 1) / 0x1000; p++)
				code[p] = true;
	for (u32 p = 0, run = 0; p <= code.size(); p++)
	{
		if (p < code.size() && !code[p])
		{
			run++;
			continue;
		}
		if (run * 0x1000 > scratchSize)
		{
			scratchSize = run * 0x1000;
			scratch = (p - run) * 0x1000;
		}
		run = 0;
	}
	AOT_CHECK(scratchSize >= 0x100000, "check: no megabyte of RAM is free of the image's blocks");
	Random r{ 132 };
	for (u32 i = 0; i < RAM_SIZE; i += 4)
	{
		const u32 v = anyWord(r);
		memcpy(&mem_b[i], &v, 4);
	}
	for (const ImageBlock& b : imageBlocks)
		if (u8 *p = GetMemPtr(b.vaddr, b.size))
			memcpy(p, b.bytes, b.size);
	firstRam.assign(&mem_b[0], &mem_b[0] + RAM_SIZE);

	InterruptMask(sh4_IRL_9, true);
	table = importsCopy();
	const std::pair<const char *, void *> Here[] = {
		{ "addrspace::read8SX32", (void *)&checkRead8s }, { "addrspace::read16SX32", (void *)&checkRead16s },
		{ "addrspace::read32", (void *)&checkRead<u32> }, { "addrspace::read64", (void *)&checkRead<u64> },
		{ "addrspace::write8", (void *)&checkWrite<u8> }, { "addrspace::write16", (void *)&checkWrite<u16> },
		{ "addrspace::write32", (void *)&checkWrite<u32> }, { "addrspace::write64", (void *)&checkWrite<u64> },
		{ "rdv_FailedToFindBlock", (void *)&checkMiss }, { "rdv_BlockCheckFail", (void *)&checkFail },
	};
	for (const auto& h : Here)
		table[slotNamed(h.first)] = h.second;
	table[slotOfOpcode(REIOS_OPCODE)] = (void *)&checkTrap;
	OpPtr[REIOS_OPCODE] = &checkTrap;
	for (Unfinished& u : unfinished)
	{
		u.core = OpPtr[u.op];
		table[slotOfOpcode(u.op)] = (void *)&checkUnfinished;
		for (u32 op = 0; op < 0x10000; op++)
			if ((op & u.mask) == u.op)
				OpPtr[op] = &checkUnfinished;
	}
	ReadMem8 = &checkRead<u8>;
	ReadMem16 = &checkRead<u16>;
	ReadMem32 = &checkRead<u32>;
	ReadMem64 = &checkRead<u64>;
	WriteMem8 = &checkWrite<u8>;
	WriteMem16 = &checkWrite<u16>;
	WriteMem32 = &checkWrite<u32>;
	WriteMem64 = &checkWrite<u64>;
}

}	// namespace

[[noreturn]] void checkImage()
{
	const auto began = std::chrono::steady_clock::now();
	prepare();
	std::vector<Trial> batch;
	u32 pairs = 0, notRun = 0, otherwise = 0, conditionals = 0, oneWay = 0;
	for (u32 i = 0; i < imageBlocks.size(); i++)
	{
		const ImageBlock& b = imageBlocks[i];
		u32 after = 0, away = 0;
		bool conditional = false;
		for (u32 mode = 0; mode < ModeCount; mode++)
		{
			if (!b.serves(mode))
				continue;
			pairs++;
			InterpBlock e;
			Sh4cntx.fpscr = keyFpscr(mode);
			Sh4cntx.sr.FD = 0;
			if (!decode(b.vaddr, e) || e.size != b.size || memcmp(e.bytes.data(), b.bytes, b.size))
			{
				if (otherwise++ < MostNamed)
					fprintf(stderr, "flycast AOT check: %08x mode %x: the image's block has %u bytes, the decoder's %u, or others\n", b.vaddr, mode, b.size, e.size);
				continue;
			}
			u32 ran = 0;
			// a block with no FPU op is one code for every mode: its trials are spread over them all
			for (u32 t = 0; t < (b.fpu() ? Trials : Trials / 4); t++)
			{
				std::string why;
				const Trial trial{ i, mode, t };
				if (!runTrial(trial, e, why))
					continue;
				ran++;
				if (!atCheck && interpSide.events[1] == 0)
					(interpSide.ctx.pc == b.vaddr + b.size ? after : away)++;
				if (!why.empty())
					differs(trial, why);
				batch.push_back(trial);
				if (batch.size() == SweepEvery)
				{
					if (!ramIsFirst())
						findStray(batch);
					batch.clear();
				}
			}
			notRun += ran == 0;
			conditional = conditional || BET_GET_CLS(e.type) == BET_CLS_COND;
		}
		conditionals += conditional;
		oneWay += conditional && (after == 0 || away == 0);
	}
	if (!ramIsFirst())
		findStray(batch);
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
	fprintf(stderr, "flycast AOT check: %zu blocks, %u with their modes, %llu trials (%llu with a time slice to take, %llu taking an interrupt), %.1f s; %u not run, %u decoded otherwise\n",
			imageBlocks.size(), pairs, (unsigned long long)n.trials, (unsigned long long)n.slices, (unsigned long long)n.interrupted, seconds, notRun, otherwise);
	for (size_t k = 0; k < std::size(EndName); k++)
		fprintf(stderr, "flycast AOT check: %llu ended in %s\n", (unsigned long long)n.taken[k], EndName[k]);
	fprintf(stderr, "flycast AOT check: %llu draws left out (the block's own bytes written); %llu trials met an op the core ends on; of %u blocks with a conditional exit, %u left by one way alone\n",
			(unsigned long long)n.redrawn, (unsigned long long)n.unfinished, conditionals, oneWay);
	for (const auto& k : n.kinds)
		fprintf(stderr, "flycast AOT check: %llu trials differ by %s\n", (unsigned long long)k.second, k.first.c_str());
	fprintf(stderr, "flycast AOT check: %llu trials differ, at %zu addresses\n", (unsigned long long)n.differ, named.size());
	fflush(stderr);
	_exit(n.differ != 0 || notRun != 0 || otherwise != 0 ? 3 : 0);
}

}	// namespace aot
#endif
